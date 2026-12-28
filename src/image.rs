//! Crop + resize + normalise into the network input.
use crate::capture::Frame;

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

/// Bilinear sampling; pixels outside the frame become `pad`.
pub fn crop_to_chw(f: &Frame, c: Crop, w: usize, h: usize, n: &Norm, out: &mut [f32]) {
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
pub fn crop_to_half(f: &Frame, c: Crop, w: usize, h: usize, n: &Norm, out: &mut [[u16; 16]]) {
    assert_eq!(out.len(), w * h);
    crop(f, c, w, h, n, |size| out.chunks_mut(size).map(Interleaved));
}

/// `bands` splits the output into parts of the given number of pixels.
fn crop<P: Put, I: Iterator<Item = P>>(
    f: &Frame,
    c: Crop,
    w: usize,
    h: usize,
    n: &Norm,
    bands: impl FnOnce(usize) -> I,
) {
    let xs: Vec<(isize, f32)> = (0..w)
        .map(|x| {
            let s = c.x0 + x as f32 * c.step;
            (s.floor() as isize, s - s.floor())
        })
        .collect();
    let scale = [1.0 / n.std[0], 1.0 / n.std[1], 1.0 / n.std[2]];
    let pad: [f32; 3] = std::array::from_fn(|k| (n.pad - n.mean[k]) * scale[k]);
    // Latency counts here, so spread the rows over a few threads.
    let rows = h.div_ceil(THREADS);
    std::thread::scope(|sc| {
        for (i, out) in bands(rows * w).enumerate() {
            let xs = &xs;
            let work = move || band(f, c, w, i * rows, xs, n, scale, pad, out);
            if (i + 1) * rows >= h {
                work();
            } else {
                sc.spawn(work);
            }
        }
    });
}

const THREADS: usize = 4;

/// Rows of the output starting at `y0`.
#[allow(clippy::too_many_arguments)]
fn band<P: Put>(
    f: &Frame,
    c: Crop,
    w: usize,
    y0: usize,
    xs: &[(isize, f32)],
    n: &Norm,
    scale: [f32; 3],
    pad: [f32; 3],
    mut out: P,
) {
    for y in 0..out.len() / w {
        let sy = c.y0 + (y0 + y) as f32 * c.step;
        let iy = sy.floor() as isize;
        let fy = sy - sy.floor();
        let at = y * w;
        if iy < 0 || iy + 1 >= f.h as isize {
            for x in 0..w {
                out.put(at + x, pad);
            }
            continue;
        }
        let r0 = &f.data[iy as usize * f.w * 4..][..f.w * 4];
        let r1 = &f.data[(iy as usize + 1) * f.w * 4..][..f.w * 4];
        for (x, &(ix, fx)) in xs.iter().enumerate() {
            if ix < 0 || ix + 1 >= f.w as isize {
                out.put(at + x, pad);
                continue;
            }
            let i = ix as usize * 4;
            let (p0, p1) = (&r0[i..i + 8], &r1[i..i + 8]);
            let v = std::array::from_fn(|k| {
                let o = n.order[k];
                let a = p0[o] as f32 + (p0[o + 4] as f32 - p0[o] as f32) * fx;
                let b = p1[o] as f32 + (p1[o + 4] as f32 - p1[o] as f32) * fx;
                (a + (b - a) * fy - n.mean[k]) * scale[k]
            });
            out.put(at + x, v);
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
        let f = Frame {
            w: 40,
            h: 50,
            data: (0..40 * 50 * 4)
                .map(|i| (i * 7 % 251) as u8)
                .collect::<Vec<_>>()
                .into(),
            t: 0.0,
            jpeg: None,
            at: std::time::Instant::now(),
        };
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
            pad: 0.0,
        };
        let (mut a, mut b) = (vec![0.0; 3 * w * h], vec![[0; 16]; w * h]);
        crop_to_chw(&f, c, w, h, &n, &mut a);
        crop_to_half(&f, c, w, h, &n, &mut b);
        for (i, p) in b.iter().enumerate() {
            let v = [a[i], a[w * h + i], a[2 * w * h + i], 0.0];
            assert_eq!(p[..4], halves(v));
            assert_eq!(p[4..], [0; 12]);
        }
    }
}
