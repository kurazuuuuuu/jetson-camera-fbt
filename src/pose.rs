//! Pose of one person, from one of two networks:
//! - RTMW3D on the GPU: 133 keypoints, image x/y plus root-relative depth.
//! - RTMPose body26 on an NVDLA core and the CPU: body and feet, without depth.
//!
//! The first 23 keypoints are the same for both, and so is the range of their confidences.
use crate::capture::Frame;
use crate::detect::Box4;
use crate::head::{self, Head};
use crate::image::{crop_to_chw, crop_to_half, Crop, Norm};
use crate::trt::{Engine, Running, Slot};
use anyhow::{ensure, Context, Result};
use std::path::Path;
use std::time::{Duration, Instant};

pub const NUM_KPTS: usize = 133;
/// Metres; from MMPose's SimCC3DLabel codec.
const Z_RANGE: f32 = 2.1744869;
const SPLIT: f32 = 2.0;
const PADDING: f32 = 1.25;
/// Output names of the x/y/z heads in the exports we know (RTMW3D-l, RTMW3D-x).
const OUTPUTS: [[&str; 3]; 2] = [
    ["simcc_x", "simcc_y", "simcc_z"],
    ["output", "1554", "1556"],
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

enum Kind {
    /// RTMW3D and its output names.
    Whole([&'static str; 3]),
    /// Body26.
    Body(Head),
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
    crop: Crop,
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
    /// Body26 on an NVDLA core. The weights of its head are next to the engine, as `.head`.
    pub fn load_dla(path: &Path, core: u8, slots: usize) -> Result<(Self, Vec<Slot>)> {
        let (eng, slots) = Engine::load(path, slots, Some(core))?;
        let i = eng.input()?;
        ensure!(
            i.half && i.dims.len() == 4 && i.dims[1] == 3,
            "unexpected pose input {:?}",
            i.dims
        );
        let (h, w) = (i.dims[2], i.dims[3]);
        let o = eng.only_output()?;
        ensure!(
            o.half && o.dims == [1, head::CHANNELS, h / 32, w / 32],
            "unexpected pose output {:?}",
            o.dims
        );
        let cells = (h / 32) * (w / 32);
        let kind = Kind::Body(Head::load(
            &path.with_extension("head"),
            cells,
            w * 2,
            h * 2,
        )?);
        Ok((Self { eng, kind, w, h }, slots))
    }

    /// RTMW3D on the GPU.
    pub fn load(path: &Path, slots: usize) -> Result<(Self, Vec<Slot>)> {
        let (eng, slots) = Engine::load(path, slots, None)?;
        let d = eng.input()?.dims.clone();
        ensure!(d.len() == 4, "unexpected pose input {d:?}");
        let (h, w) = (d[2], d[3]);
        let out = *OUTPUTS
            .iter()
            .find(|o| o.iter().all(|n| eng.output(n).is_ok()))
            .context("not a known RTMW3D export")?;
        let bins = |n: &str| -> Result<usize> {
            let t = eng.output(n)?;
            ensure!(
                t.dims.len() == 3 && t.dims[1] == NUM_KPTS,
                "unexpected shape for {n}: {:?}",
                t.dims
            );
            Ok(t.dims[2])
        };
        ensure!(
            bins(out[0])? == w * 2 && bins(out[1])? == h * 2,
            "x/y outputs do not match input size"
        );
        bins(out[2])?;
        let kind = Kind::Whole(out);
        Ok((Self { eng, kind, w, h }, slots))
    }

    /// Copies the person into the slot's input.
    pub fn crop(&self, f: &Frame, b: Box4, slot: &mut Slot) -> Crop {
        let step = ((b[2] - b[0]) / self.w as f32).max((b[3] - b[1]) / self.h as f32) * PADDING;
        let c = Crop {
            x0: (b[0] + b[2] - step * self.w as f32) / 2.0,
            y0: (b[1] + b[3] - step * self.h as f32) / 2.0,
            step,
        };
        let (w, h) = (self.w, self.h);
        match self.kind {
            Kind::Whole(_) => crop_to_chw(f, c, w, h, &NORM, self.eng.input_mut(slot)),
            Kind::Body(_) => crop_to_half(f, c, w, h, &NORM, self.eng.input_half(slot)),
        }
        c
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
            Kind::Whole(out) => {
                let [x, y, z] = [
                    self.eng.output(out[0])?,
                    self.eng.output(out[1])?,
                    self.eng.output(out[2])?,
                ];
                let nz = z.dims[2];
                let [x, y, z] = [x, y, z].map(|t| self.eng.data(t, &slot));
                let mut k = self.locate(p.crop, x, y);
                for (k, z) in k.iter_mut().zip(z.chunks(nz)) {
                    k.z = depth_from_bin(soft_peak(z), nz);
                }
                k
            }
            Kind::Body(head) => {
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
}
