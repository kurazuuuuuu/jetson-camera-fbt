//! RTMDet-nano person detector (raw head outputs).
use crate::capture::Frame;
use crate::image::{Crop, Norm};
use crate::trt::{Engine, Slot};
use anyhow::{ensure, Context, Result};
use std::path::Path;

pub type Box4 = [f32; 4];

/// (stride, class logits, l/t/r/b distances in input pixels)
const HEADS: [(usize, &str, &str); 3] =
    [(8, "y", "y.4"), (16, "y.8", "y.12"), (32, "y.16", "y.20")];
const NORM: Norm = Norm {
    order: [0, 1, 2],
    mean: [103.53, 116.28, 123.675],
    std: [57.375, 57.12, 58.395],
    pad: 114.0,
};

pub struct Detector {
    eng: Engine,
    /// Absent only while the GPU runs.
    slot: Option<Slot>,
    size: usize,
}

impl Detector {
    pub fn load(path: &Path) -> Result<Self> {
        let (eng, mut slots) = Engine::load(path, 1)?;
        let d = eng.input()?.dims.clone();
        ensure!(
            d.len() == 4 && d[2] == d[3],
            "unexpected detector input {d:?}"
        );
        for (s, c, r) in HEADS {
            let g = d[2] / s;
            ensure!(
                eng.output(c)?.dims[2..] == [g, g],
                "unexpected shape for {c}"
            );
            ensure!(
                eng.output(r)?.dims[1..] == [4, g, g],
                "unexpected shape for {r}"
            );
        }
        Ok(Self {
            size: d[2],
            eng,
            slot: slots.pop(),
        })
    }

    /// Largest confident person. With a single target no NMS is needed: take the
    /// best-scoring cell, preferring larger boxes.
    pub fn detect(&mut self, f: &Frame, thr: f32) -> Result<Option<Box4>> {
        let step = f.w.max(f.h) as f32 / self.size as f32;
        let crop = Crop {
            x0: 0.0,
            y0: 0.0,
            step,
        };
        let mut slot = self.slot.take().context("detector failed before")?;
        let input = self.eng.input_mut(&mut slot);
        f.crop_to_chw(crop, self.size, self.size, &NORM, input)?;
        let slot = self.slot.insert(self.eng.wait(self.eng.submit(slot)?)?);
        let mut best: Option<(f32, Box4)> = None;
        for (s, c, r) in HEADS {
            let g = self.size / s;
            let cls = &self.eng.data(self.eng.output(c)?, slot)[..g * g];
            let reg = self.eng.data(self.eng.output(r)?, slot);
            for (i, &logit) in cls.iter().enumerate() {
                let p = 1.0 / (1.0 + (-logit).exp());
                if p < thr {
                    continue;
                }
                let (cx, cy) = ((i % g * s) as f32, (i / g * s) as f32);
                let d = |k: usize| reg[k * g * g + i];
                let b = [cx - d(0), cy - d(1), cx + d(2), cy + d(3)].map(|v| v * step);
                if b[2] <= b[0] || b[3] <= b[1] {
                    continue;
                }
                let rank = p * ((b[2] - b[0]) * (b[3] - b[1])).sqrt();
                if best.map_or(true, |(q, _)| rank > q) {
                    best = Some((rank, b));
                }
            }
        }
        Ok(best.map(|(_, b)| b))
    }
}
