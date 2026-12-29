//! Crop + resize + normalise into the network input.

/// Tightly packed BGRx, width and height.
pub type Picture<'a> = (&'a [u8], usize, usize);

/// Source region mapped onto the network input: src = origin + dst * step.
#[derive(Clone, Copy, Debug)]
pub struct Crop {
    pub x0: f32,
    pub y0: f32,
    pub step: f32,
}

pub struct Norm {
    /// Byte offset in BGRx for each output channel.
    pub order: [usize; 3],
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub pad: f32,
}

/// Three planes of f32, for the GPU.
struct Planar<'a>([&'a mut [f32]; 3]);

/// Pixels of 16 half floats, of which the last 12 stay as they are, for the NVDLA.
struct Interleaved<'a>(&'a mut [[u16; 16]]);

trait Put: Send {
    fn len(&self) -> usize;
    fn put(&mut self, i: usize, v: [f32; 3]);
}

impl Put for Planar<'_> {
    fn len(&self) -> usize {
        self.0[0].len()
    }
    #[inline(always)]
    fn put(&mut self, i: usize, v: [f32; 3]) {
        for k in 0..3 {
            self.0[k][i] = v[k];
        }
    }
}

impl Put for Interleaved<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }
    #[inline(always)]
    fn put(&mut self, i: usize, v: [f32; 3]) {
        self.0[i][..4].copy_from_slice(&halves([v[0], v[1], v[2], 0.0]));
    }
}

/// Four floats as half floats. The compiler has no stable type for them yet.
#[inline(always)]
fn halves(v: [f32; 4]) -> [u16; 4] {
    use std::arch::{aarch64::*, asm};
    let mut out = [0; 4];
    // SAFETY: plain register arithmetic; both arrays have the size that is read or written.
    unsafe {
        let mut r = vreinterpretq_u16_f32(vld1q_f32(v.as_ptr()));
        asm!("fcvtn {0:v}.4h, {0:v}.4s", inout(vreg) r, options(pure, nomem, nostack));
        vst1_u16(out.as_mut_ptr(), vget_low_u16(r));
    }
    out
}

/// Each pixel is the mean of 3x3 points, `step / 3` apart, because a single one would skip most of the
/// picture and turn noise and small movements into shaking joints. Points are bilinear; outside the
/// frame they are `pad`.
pub fn crop_to_chw(f: Picture, c: Crop, w: usize, h: usize, n: &Norm, out: &mut [f32]) {
    assert_eq!(out.len(), 3 * w * h);
    let (r, rest) = out.split_at_mut(w * h);
    let (g, b) = rest.split_at_mut(w * h);
    crop(f, c, w, h, n, |size| {
        let gb = g.chunks_mut(size).zip(b.chunks_mut(size));
        r.chunks_mut(size)
            .zip(gb)
            .map(|(r, (g, b))| Planar([r, g, b]))
    });
}

/// The same for engines with half inputs.
pub fn crop_to_half(f: Picture, c: Crop, w: usize, h: usize, n: &Norm, out: &mut [[u16; 16]]) {
    assert_eq!(out.len(), w * h);
    crop(f, c, w, h, n, |size| out.chunks_mut(size).map(Interleaved));
}

/// `bands` splits the output into parts of the given number of pixels.
fn crop<P: Put, I: Iterator<Item = P>>(
    f: Picture,
    c: Crop,
    w: usize,
    h: usize,
    n: &Norm,
    bands: impl FnOnce(usize) -> I,
) {
    let xs = Axis::new(c.x0, c.step, w, f.1);
    let ys = Axis::new(c.y0, c.step, h, f.2);
    let scale = [1.0 / n.std[0], 1.0 / n.std[1], 1.0 / n.std[2]];
    // Latency counts here, so spread the rows over a few threads.
    let rows = h.div_ceil(THREADS);
    std::thread::scope(|sc| {
        for (i, out) in bands(rows * w).enumerate() {
            let (xs, ys) = (&xs, &ys.at[i * rows..]);
            let work = move || band(f, xs, ys, n, scale, out);
            if (i + 1) * rows >= h {
                work();
            } else {
                sc.spawn(work);
            }
        }
    });
}

const THREADS: usize = 4;

/// What the output needs along x or y. The 3x3 points are the same three in every row and column, so
/// both directions can be summed one after the other.
struct Axis {
    at: Vec<Taps>,
}

struct Taps {
    /// First pixel of the frame, and the weights from there on.
    first: usize,
    weights: Vec<f32>,
    /// How many of the three points are inside the frame.
    inside: f32,
}

impl Axis {
    fn new(origin: f32, step: f32, len: usize, frame: usize) -> Self {
        let taps = |i: usize| {
            let mut t = Taps {
                first: 0,
                weights: vec![],
                inside: 0.0,
            };
            for k in [-1.0, 0.0, 1.0] {
                let s = origin + (i as f32 + k / 3.0) * step;
                let (p, f) = (s.floor(), s - s.floor());
                if p < 0.0 || p as usize + 1 >= frame {
                    continue;
                }
                if t.weights.is_empty() {
                    t.first = p as usize;
                }
                let p = p as usize - t.first;
                t.weights.resize(p + 2, 0.0);
                t.weights[p] += 1.0 - f;
                t.weights[p + 1] += f;
                t.inside += 1.0;
            }
            t
        };
        Self {
            at: (0..len).map(taps).collect(),
        }
    }
}

/// The output rows `ys`, as many as fit into `out`.
fn band<P: Put>(f: Picture, xs: &Axis, ys: &[Taps], n: &Norm, scale: [f32; 3], mut out: P) {
    let (data, fw, _) = f;
    let w = xs.at.len();
    let ys = &ys[..out.len() / w];
    let used = || ys.iter().filter(|t| t.inside > 0.0);
    let top = used().next().map_or(0, |t| t.first);
    let end = used().last().map_or(0, |t| t.first + t.weights.len());
    // First along x, for all rows of the frame that are needed.
    let mut sums = Vec::with_capacity((end - top) * w);
    for y in top..end {
        let row = &data[y * fw * 4..][..fw * 4];
        sums.extend(xs.at.iter().map(|t| {
            let mut v = [0.0; 3];
            let pixels = row[t.first * 4..].chunks_exact(4);
            for (p, weight) in pixels.zip(&t.weights) {
                for k in 0..3 {
                    v[k] += p[n.order[k]] as f32 * weight;
                }
            }
            v
        }));
    }
    let mut line = vec![[0.0; 3]; w];
    for (y, t) in ys.iter().enumerate() {
        line.fill([0.0; 3]);
        for (i, weight) in t.weights.iter().enumerate() {
            let from = &sums[(t.first - top + i) * w..][..w];
            for (v, s) in line.iter_mut().zip(from) {
                for k in 0..3 {
                    v[k] += s[k] * weight;
                }
            }
        }
        for (x, v) in line.iter().enumerate() {
            let outside = n.pad * (9.0 - t.inside * xs.at[x].inside);
            let v = std::array::from_fn(|k| ((v[k] + outside) / 9.0 - n.mean[k]) * scale[k]);
            out.put(y * w + x, v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_to_half() {
        assert_eq!(
            halves([1.0, -2.0, 0.0, 65504.0]),
            [0x3c00, 0xc000, 0, 0x7bff]
        );
    }

    #[test]
    fn both_layouts_hold_the_same_picture() {
        let (w, h) = (48, 64);
        let data: Vec<_> = (0..40 * 50 * 4).map(|i| (i * 7 % 251) as u8).collect();
        let f = (&data[..], 40, 50);
        // Reaches beyond the picture on every side.
        let c = Crop {
            x0: -3.3,
            y0: -4.1,
            step: 0.97,
        };
        let n = Norm {
            order: [2, 1, 0],
            mean: [120.0, 110.0, 100.0],
            std: [58.0, 57.0, 56.0],
            pad: 7.0,
        };
        let (mut a, mut b) = (vec![0.0; 3 * w * h], vec![[0; 16]; w * h]);
        crop_to_chw(f, c, w, h, &n, &mut a);
        crop_to_half(f, c, w, h, &n, &mut b);
        for (i, p) in b.iter().enumerate() {
            let v = [a[i], a[w * h + i], a[2 * w * h + i], 0.0];
            assert_eq!(p[..4], halves(v));
            assert_eq!(p[4..], [0; 12]);
        }
        // The nine points one by one, as on the GPU.
        let point = |x: f32, y: f32| {
            let (ix, iy) = (x.floor(), y.floor());
            if ix < 0.0 || iy < 0.0 || ix + 1.0 >= 40.0 || iy + 1.0 >= 50.0 {
                return n.pad;
            }
            let at = |x: f32, y: f32| data[(y as usize * 40 + x as usize) * 4 + n.order[0]] as f32;
            let row = |y| at(ix, y) + (at(ix + 1.0, y) - at(ix, y)) * (x - ix);
            row(iy) + (row(iy + 1.0) - row(iy)) * (y - iy)
        };
        for (i, v) in a[..w * h].iter().enumerate() {
            let near =
                |o: f32, i: usize, k: usize| o + (i as f32 + (k as f32 - 1.0) / 3.0) * c.step;
            let sum: f32 = (0..9)
                .map(|k| point(near(c.x0, i % w, k % 3), near(c.y0, i / w, k / 3)))
                .sum();
            let want = (sum / 9.0 - n.mean[0]) / n.std[0];
            assert!((v - want).abs() < 1e-3, "{i}: {v} {want}");
        }
    }
}
