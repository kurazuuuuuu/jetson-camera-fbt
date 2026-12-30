//! Pose of one person, from one of the networks in `Network`. The first 23 keypoints are the same for
//! all of them, and so is the range of their confidences.
use crate::capture::Frame;
use crate::detect::Box4;
use crate::head::{self, Head};
use crate::image::{Crop, Norm};
use crate::trt::{Engine, Running, Slot, Tensor};
use anyhow::{ensure, Context, Result};
use std::path::Path;
use std::time::{Duration, Instant};

/// Keypoints of RTMW3D.
const NUM_KPTS: usize = 133;
/// Metres; from MMPose's SimCC3DLabel codec.
const Z_RANGE: f32 = 2.1744869;
const SPLIT: f32 = 2.0;
const PADDING: f32 = 1.25;
/// Output names of body26, and those of the exports of RTMW3D that we know (l and x). The third is the
/// depth.
const BODY: &[&str] = &["simcc_x", "simcc_y"];
const DEPTH: [&[&str]; 2] = [
    &["simcc_x", "simcc_y", "simcc_z"],
    &["output", "1554", "1556"],
];
/// Where our keypoints are among those of body26.
const HALPE26: [usize; 23] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 22, 24, 21, 23, 25,
];
const NORM: Norm = Norm {
    order: [2, 1, 0],
    mean: [123.675, 116.28, 103.53],
    std: [58.395, 57.12, 57.375],
    pad: 0.0,
};

#[derive(Clone, Copy, Default, Debug)]
pub struct Keypoint {
    pub u: f32,
    pub v: f32,
    /// Metres relative to the body root, positive away from the camera; zero if unknown.
    pub z: f32,
    pub score: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum Network {
    /// RTMPose body26 on the GPU: body and feet of every picture. No depth, which matters only while
    /// no headset is tracked
    Body,
    /// RTMW3D on the GPU: several times slower, with depth
    Depth,
    /// The network of `body` on an NVDLA core and the CPU: slower, to compare with
    Dla,
}

impl Network {
    /// Its engine, unless another one is asked for.
    pub fn engine(self) -> &'static Path {
        Path::new(match self {
            Self::Body => "/mnt/nas/fbt/models/m26_256_gpu_fp16.engine",
            Self::Depth => "/mnt/nas/fbt/models/rtmw3d-l_fp16.engine",
            // The weights of its head are next to it, as .head.
            Self::Dla => "/mnt/nas/fbt/models/m26_256_dla_fp16.engine",
        })
    }

    /// Pictures under way at once. Two keep the network busy; three help if everything around the
    /// network takes longer than the network.
    pub fn slots(self) -> usize {
        match self {
            Self::Body | Self::Depth => 2,
            Self::Dla => 3,
        }
    }

    fn name(self) -> String {
        let v = clap::ValueEnum::to_possible_value(&self).expect("none is skipped");
        format!("--pose {}", v.get_name())
    }
}

enum Kind {
    /// The names of its outputs, which are rows of x, y and maybe z for each keypoint.
    Rows(&'static [&'static str]),
    /// The outputs of the head come from the CPU.
    Cut(Head),
}

/// Which network has these inputs and outputs, their names as in `Kind`, and the width and height of
/// its picture.
fn recognise(io: &[Tensor]) -> Option<(Network, &'static [&'static str], [usize; 2])> {
    let i = io.iter().find(|t| t.is_input)?;
    let [1, 3, h, w] = i.dims[..] else {
        return None;
    };
    let mut out = io.iter().filter(|t| !t.is_input);
    if i.half {
        let only = out.next().filter(|t| t.half && out.next().is_none())?;
        let fits = only.dims == [1, head::CHANNELS, h / 32, w / 32];
        return fits.then_some((Network::Dla, &[], [w, h]));
    }
    let rows = |name: &str| {
        let t = io.iter().find(|t| !t.is_input && t.name == name)?;
        match t.dims[..] {
            [1, keypoints, bins] if !t.half => Some((keypoints, bins)),
            _ => None,
        }
    };
    let has = |names: &[&str], n: usize| {
        let sides = [Some((n, w * 2)), Some((n, h * 2))];
        [names[0], names[1]].map(rows) == sides
            && names[2..].iter().all(|z| rows(z).is_some_and(|z| z.0 == n))
    };
    if has(BODY, 26) {
        return Some((Network::Body, BODY, [w, h]));
    }
    let names = DEPTH.into_iter().find(|o| has(o, NUM_KPTS))?;
    Some((Network::Depth, names, [w, h]))
}

pub struct PoseNet {
    eng: Engine,
    kind: Kind,
    w: usize,
    h: usize,
}

/// An inference on its way through the GPU or NVDLA.
pub struct Pending {
    run: Running,
    pub crop: Crop,
    pub submitted: Instant,
    /// CPU time it took to queue all the kernels; the GPU starts on the first ones meanwhile.
    pub queueing: Duration,
}

/// Peak position with parabolic sub-bin refinement, and peak value.
fn peak(row: &[f32]) -> (f32, f32) {
    let (mut i, mut m) = (0, f32::MIN);
    for (k, &v) in row.iter().enumerate() {
        if v > m {
            (i, m) = (k, v);
        }
    }
    let mut p = i as f32;
    if i > 0 && i + 1 < row.len() {
        let (a, c) = (row[i - 1], row[i + 1]);
        let d = a - 2.0 * m + c;
        if d < -1e-6 {
            p += (0.5 * (a - c) / d).clamp(-0.5, 0.5);
        }
    }
    (p, m)
}

/// Expectation over the bins around the peak. Depth responses are broad and often
/// have several near-equal peaks, so the bare maximum jumps between them.
fn soft_peak(row: &[f32]) -> f32 {
    let top = row.iter().copied().fold(f32::MIN, f32::max);
    let floor = top * 0.5;
    let (mut sum, mut at) = (0.0, 0.0);
    for (i, &v) in row.iter().enumerate() {
        let w = (v - floor).max(0.0);
        sum += w;
        at += w * i as f32;
    }
    if sum > 0.0 {
        at / sum
    } else {
        peak(row).0
    }
}

fn depth_from_bin(bin: f32, bins: usize) -> f32 {
    (bin / (bins as f32 / 2.0) - 1.0) * Z_RANGE
}

impl PoseNet {
    /// `network` is what the engine has to be.
    pub fn load(path: &Path, network: Network) -> Result<(Self, Vec<Slot>)> {
        let (eng, slots) = Engine::load(path, network.slots())?;
        let (want, file) = (network.name(), path.display());
        let (found, names, [w, h]) = recognise(&eng.io).with_context(|| {
            let io: Vec<_> = eng.io.iter().map(|t| (&t.name, &t.dims)).collect();
            format!("{file} is not a network for {want}, but one with {io:?}")
        })?;
        ensure!(
            found == network,
            "{file} is for {}, not for {want}",
            found.name()
        );
        let kind = match network {
            Network::Dla => {
                let cells = (h / 32) * (w / 32);
                let head = path.with_extension("head");
                Kind::Cut(Head::load(&head, cells, w * 2, h * 2)?)
            }
            Network::Body | Network::Depth => Kind::Rows(names),
        };
        Ok((Self { eng, kind, w, h }, slots))
    }

    /// Whether it tells depths.
    pub fn depth(&self) -> bool {
        matches!(self.kind, Kind::Rows([_, _, _]))
    }

    /// Copies the person into the slot's input.
    pub fn crop(&self, f: &Frame, b: Box4, slot: &mut Slot) -> Result<Crop> {
        let step = ((b[2] - b[0]) / self.w as f32).max((b[3] - b[1]) / self.h as f32) * PADDING;
        let c = Crop {
            x0: (b[0] + b[2] - step * self.w as f32) / 2.0,
            y0: (b[1] + b[3] - step * self.h as f32) / 2.0,
            step,
        };
        let (w, h) = (self.w, self.h);
        match self.kind {
            Kind::Rows(_) => f.crop_to_chw(c, w, h, &NORM, self.eng.input_mut(slot))?,
            Kind::Cut(_) => f.crop_to_half(c, w, h, &NORM, self.eng.input_half(slot))?,
        }
        Ok(c)
    }

    /// Queues the inference; does not wait for the GPU.
    pub fn submit(&self, slot: Slot, crop: Crop) -> Result<Pending> {
        let submitted = Instant::now();
        let run = self.eng.submit(slot)?;
        Ok(Pending {
            run,
            crop,
            submitted,
            queueing: submitted.elapsed(),
        })
    }

    /// Waits for the result, and tells when the GPU or NVDLA was done with it.
    pub fn finish(&self, p: Pending) -> Result<(Slot, Instant, Vec<Keypoint>)> {
        let slot = self.eng.wait(p.run)?;
        let done = Instant::now();
        let k = match &self.kind {
            Kind::Rows(names) => {
                let rows = |i: usize| -> Result<_> {
                    let t = self.eng.output(names[i])?;
                    Ok((self.eng.data(t, &slot), t.dims[2]))
                };
                let mut k = self.locate(p.crop, rows(0)?.0, rows(1)?.0);
                if self.depth() {
                    let (z, bins) = rows(2)?;
                    for (k, z) in k.iter_mut().zip(z.chunks(bins)) {
                        k.z = depth_from_bin(soft_peak(z), bins);
                    }
                    k
                } else {
                    HALPE26.map(|i| k[i]).to_vec()
                }
            }
            Kind::Cut(head) => {
                let (x, y) = head.run(self.eng.data_half(self.eng.only_output()?, &slot));
                self.locate(p.crop, &x, &y)
            }
        };
        Ok((slot, done, k))
    }

    /// Keypoints without depth from the rows of the x and y outputs.
    fn locate(&self, c: Crop, x: &[f32], y: &[f32]) -> Vec<Keypoint> {
        x.chunks(self.w * 2)
            .zip(y.chunks(self.h * 2))
            .map(|(x, y)| {
                let ((px, sx), (py, sy)) = (peak(x), peak(y));
                Keypoint {
                    u: c.x0 + px / SPLIT * c.step,
                    v: c.y0 + py / SPLIT * c.step,
                    z: 0.0,
                    score: sx.min(sy),
                }
            })
            .collect()
    }
}

/// Box around confident body and foot keypoints, used to track without the detector.
pub fn body_box(k: &[Keypoint], thr: f32) -> Option<Box4> {
    let good: Vec<_> = k[..23].iter().filter(|p| p.score > thr).collect();
    if good.len() < 10 {
        return None;
    }
    let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for p in good {
        b = [b[0].min(p.u), b[1].min(p.v), b[2].max(p.u), b[3].max(p.v)];
    }
    // Keypoints sit inside the silhouette; grow towards what the detector returns.
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    let m = 0.06 * w.max(h);
    (h > 20.0 || w > 20.0).then_some([b[0] - m, b[1] - m, b[2] + m, b[3] + m])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_refines_between_bins() {
        let row: Vec<f32> = (0..20)
            .map(|i| (-(i as f32 - 7.3).powi(2) / 50.0).exp())
            .collect();
        assert!((peak(&row).0 - 7.3).abs() < 0.02);
        assert_eq!(peak(&[3.0, 1.0]).0, 0.0);
    }

    #[test]
    fn depth_is_zero_at_centre_bin() {
        assert_eq!(depth_from_bin(288.0, 576), 0.0);
        assert!((depth_from_bin(576.0, 576) - Z_RANGE).abs() < 1e-6);
    }

    #[test]
    fn networks_are_told_apart() {
        let input = |half| Tensor::shape("input", &[1, 3, 256, 192], true, half);
        let out = |name, dims: &[usize]| Tensor::shape(name, dims, false, false);
        let rows = |k| [("simcc_x", 384), ("simcc_y", 512)].map(|(n, b)| out(n, &[1, k, b]));
        let find = |io: Vec<Tensor>| recognise(&io).map(|r| (r.0, r.1.len(), r.2));
        let gpu = |mut io: Vec<Tensor>| {
            io.push(input(false));
            find(io)
        };
        assert_eq!(gpu(rows(26).into()), Some((Network::Body, 2, [192, 256])));
        let whole = |k| rows(133).into_iter().chain([out("simcc_z", &[1, k, 576])]);
        assert_eq!(
            gpu(whole(133).collect()),
            Some((Network::Depth, 3, [192, 256]))
        );
        let cut = || Tensor::shape("tokens", &[1, 26, 8, 6], false, true);
        assert_eq!(
            find(vec![input(true), cut()]),
            Some((Network::Dla, 0, [192, 256]))
        );
        // Another number of keypoints or bins, no picture, one output too many.
        assert!(gpu(rows(17).into()).is_none() && gpu(whole(26).collect()).is_none());
        assert!(gpu(vec![
            out("simcc_x", &[1, 26, 384]),
            out("simcc_y", &[1, 26, 384])
        ])
        .is_none());
        assert!(find(rows(26).into()).is_none());
        assert!(find(vec![input(true), cut(), cut()]).is_none());
    }

    /// Needs the Jetson, and FBT_JPEG, a directory with 1280x720 pictures of a person.
    #[test]
    #[ignore]
    fn circuit_gives_the_same_pose() {
        use crate::{capture::Data, detect::Detector, hwjpeg, jpeg};
        let (net, mut slots) = PoseNet::load(Network::Body.engine(), Network::Body).unwrap();
        let mut det =
            Detector::load(Path::new("/mnt/nas/bench/engines/rtmdet_raw_fp16.engine")).unwrap();
        let (hw, mut sw) = (
            hwjpeg::Decoder::new().unwrap(),
            jpeg::Decoder::new().unwrap(),
        );
        let mut slot = slots.pop();
        let (mut off, mut score, mut base, mut shift) = (vec![], vec![], vec![], [vec![], vec![]]);
        let dir = std::fs::read_dir(std::env::var("FBT_JPEG").unwrap()).unwrap();
        for f in dir.flatten() {
            let j = std::fs::read(f.path()).unwrap();
            let frame = |data| Frame {
                w: 1280,
                h: 720,
                turn: Default::default(),
                data,
                t: 0.0,
                at: Instant::now(),
                jpeg: Some(j.clone()),
            };
            let a = frame(Data::Pixels(sw.decode(&j, 1280, 720).unwrap()));
            let b = frame(Data::Circuit(hw.decode(&j, 1280, 720).unwrap()));
            // What one grey level up or down does to the CPU's own picture, to compare with.
            let mut noisy = sw.decode(&j, 1280, 720).unwrap().to_vec();
            let mut r = 1u32;
            for p in &mut noisy {
                r = r.wrapping_mul(1664525).wrapping_add(1013904223);
                *p = p.saturating_add_signed((r >> 24) as i8 % 2);
            }
            let c = frame(Data::Pixels(noisy.into()));
            let Some(found) = det.detect(&a, 0.5).unwrap() else {
                continue;
            };
            let other = det.detect(&b, 0.5).unwrap().unwrap();
            let area = |b: Box4| (b[2] - b[0]) * (b[3] - b[1]);
            let both = area([
                found[0].max(other[0]),
                found[1].max(other[1]),
                found[2].min(other[2]),
                found[3].min(other[3]),
            ]);
            let iou = both / (area(found) + area(other) - both);
            assert!(iou > 0.85, "{found:?} {other:?}");
            let [x, y, z] = [&a, &b, &c].map(|f| {
                let mut s = slot.take().unwrap();
                let c = net.crop(f, found, &mut s).unwrap();
                let (s, _, k) = net.finish(net.submit(s, c).unwrap()).unwrap();
                slot = Some(s);
                k
            });
            for ((x, y), z) in x
                .iter()
                .zip(&y)
                .zip(&z)
                .filter(|((x, _), _)| x.score > 0.35)
            {
                base.push((x.u - z.u).hypot(x.v - z.v));
                shift[0].push(y.u - x.u);
                shift[1].push(y.v - x.v);
                off.push((x.u - y.u).hypot(x.v - y.v));
                score.push((x.score - y.score).abs());
            }
        }
        // Otherwise the CPU would have been compared with itself.
        assert_eq!(
            crate::capture::FALLBACKS.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        let n = off.len();
        off.sort_by(f32::total_cmp);
        score.sort_by(f32::total_cmp);
        base.sort_by(f32::total_cmp);
        let mean = shift.each_ref().map(|s| s.iter().sum::<f32>() / n as f32);
        let mid = shift.map(|mut s| {
            s.sort_by(f32::total_cmp);
            eprintln!(
                "shift p5 {:.2} p25 {:.2} p75 {:.2} p95 {:.2} min {:.1} max {:.1}",
                s[n / 20],
                s[n / 4],
                s[n * 3 / 4],
                s[n * 19 / 20],
                s[0],
                s[n - 1]
            );
            s[n / 2]
        });
        eprintln!(
            "{n} joints: apart by median {:.2}, p95 {:.2}, p99 {:.2} pixels; confidence p99 {:.3}",
            off[n / 2],
            off[n * 95 / 100],
            off[n * 99 / 100],
            score[n * 99 / 100]
        );
        eprintln!(
            "mean shift {mean:.2?}, median {mid:.2?}; one grey level of noise on the CPU: median {:.2}, p95 {:.2}, p99 {:.2}",
            base[n / 2],
            base[n * 95 / 100],
            base[n * 99 / 100]
        );
        assert!(n > 500 && mid.iter().all(|s| s.abs() < 0.5));
        assert!([50, 95]
            .iter()
            .all(|p| off[n * p / 100] < 1.5 * base[n * p / 100]));
    }
}
