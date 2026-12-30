//! The Jetson's JPEG circuit, with the GPU cutting out the parts that the networks need.
//!
//! The circuit writes every picture to the same memory, so only the newest one can be used.
use crate::image::{Crop, Norm, Turn};
use anyhow::{bail, Result};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::{Arc, Mutex};

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

#[repr(C)]
struct Job {
    x0: f32,
    y0: f32,
    step: f32,
    w: c_int,
    h: c_int,
    order: [c_int; 3],
    mean: [f32; 3],
    std: [f32; 3],
    pad: f32,
    half: c_int,
    turn: c_int,
}

extern "C" {
    fn fbt_hw_new() -> *mut Raw;
    fn fbt_hw_free(h: *mut Raw);
    fn fbt_hw_error() -> *const c_char;
    fn fbt_hw_decode(h: *mut Raw, data: *const u8, len: usize, w: c_int, height: c_int) -> c_int;
    fn fbt_hw_crop(h: *mut Raw, job: *const Job, out: *mut c_void) -> c_int;
}

fn error() -> String {
    // SAFETY: a thread-local string of the shim, copied before the next call.
    unsafe { CStr::from_ptr(fbt_hw_error()) }
        .to_string_lossy()
        .into_owned()
}

struct State {
    raw: *mut Raw,
    /// Number of the picture in the circuit's memory.
    newest: u64,
}

// SAFETY: the shim selects the CUDA device on every call; the mutex keeps it to one thread at a time.
unsafe impl Send for State {}

impl Drop for State {
    fn drop(&mut self) {
        // SAFETY: created by fbt_hw_new, freed exactly once.
        unsafe { fbt_hw_free(self.raw) }
    }
}

#[derive(Clone)]
pub struct Decoder(Arc<Mutex<State>>);

/// A picture in the circuit's memory.
pub struct Picture {
    dec: Decoder,
    number: u64,
}

impl Decoder {
    pub fn new() -> Result<Self> {
        // SAFETY: no arguments; null means failure.
        let raw = unsafe { fbt_hw_new() };
        if raw.is_null() {
            bail!("{}", error());
        }
        Ok(Self(Arc::new(Mutex::new(State { raw, newest: 0 }))))
    }

    /// `jpeg` must be complete, see `jpeg::complete`: the circuit does not notice missing data.
    pub fn decode(&self, jpeg: &[u8], w: usize, h: usize) -> Result<Picture> {
        let mut s = self.0.lock().unwrap();
        s.newest += 1;
        // SAFETY: the shim only reads `jpeg`, and is done with it when it returns.
        let r = unsafe { fbt_hw_decode(s.raw, jpeg.as_ptr(), jpeg.len(), w as c_int, h as c_int) };
        if r != 0 {
            bail!("JPEG circuit: {}", error());
        }
        Ok(Picture {
            dec: self.clone(),
            number: s.newest,
        })
    }
}

impl Picture {
    /// Three planes of floats. `c` is in the picture made upright by `turn`.
    ///
    /// # Safety
    /// `out` must be memory that the GPU can write to, such as a buffer of an engine.
    pub unsafe fn crop_to_chw(
        &self,
        c: Crop,
        turn: Turn,
        w: usize,
        h: usize,
        n: &Norm,
        out: &mut [f32],
    ) -> Result<()> {
        assert_eq!(out.len(), 3 * w * h);
        self.crop(c, turn, w, h, n, false, out.as_mut_ptr().cast())
    }

    /// The same for engines with half inputs. Only the first three channels are written.
    ///
    /// # Safety
    /// `out` must be memory that the GPU can write to, such as a buffer of an engine.
    pub unsafe fn crop_to_half(
        &self,
        c: Crop,
        turn: Turn,
        w: usize,
        h: usize,
        n: &Norm,
        out: &mut [[u16; 16]],
    ) -> Result<()> {
        assert_eq!(out.len(), w * h);
        self.crop(c, turn, w, h, n, true, out.as_mut_ptr().cast())
    }

    fn crop(
        &self,
        c: Crop,
        turn: Turn,
        w: usize,
        h: usize,
        n: &Norm,
        half: bool,
        out: *mut c_void,
    ) -> Result<()> {
        let s = self.dec.0.lock().unwrap();
        if s.newest != self.number {
            bail!("a newer picture took its place");
        }
        let job = Job {
            x0: c.x0,
            y0: c.y0,
            step: c.step,
            w: w as c_int,
            h: h as c_int,
            order: n.order.map(|o| o as c_int),
            mean: n.mean,
            std: n.std,
            pad: n.pad,
            half: half.into(),
            turn: turn as c_int,
        };
        // SAFETY: the callers checked the size of `out`, and the shim waits for the GPU.
        if unsafe { fbt_hw_crop(s.raw, &job, out) } != 0 {
            bail!("cropping: {}", error());
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "jetson"))]
mod tests {
    use super::*;
    use crate::{image, jpeg};

    extern "C" {
        fn cudaMallocHost(p: *mut *mut c_void, size: usize) -> c_int;
    }

    /// GPU memory for a test; never freed.
    fn pinned<T>(n: usize) -> &'static mut [T] {
        let mut p = std::ptr::null_mut();
        let size = n * std::mem::size_of::<T>();
        // SAFETY: the result is checked, zeroed and used only here.
        unsafe {
            assert_eq!(cudaMallocHost(&mut p, size), 0);
            std::ptr::write_bytes(p.cast::<u8>(), 0, size);
            std::slice::from_raw_parts_mut(p.cast(), n)
        }
    }

    fn picture(seed: usize) -> Vec<u8> {
        let (w, h) = (1280, 720);
        let wave = |v: usize, f: f32| ((v as f32 * f).sin() * 127.0 + 128.0) as u8;
        let rgb: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w + seed, i / w);
                [wave(x, 0.02), wave(y, 0.03), wave(x + y, 0.011)]
            })
            .collect();
        let mut out = vec![];
        let mut e = jpeg_encoder::Encoder::new(&mut out, 92);
        e.set_sampling_factor(jpeg_encoder::SamplingFactor::F_2_1);
        e.set_restart_interval(80);
        e.encode(&rgb, w as u16, h as u16, jpeg_encoder::ColorType::Rgb)
            .unwrap();
        out
    }

    /// Needs the Jetson. FBT_JPEG can name a directory with real camera pictures.
    #[test]
    #[ignore]
    fn same_input_as_on_the_cpu() {
        let pics: Vec<_> = match std::env::var("FBT_JPEG") {
            Ok(d) => std::fs::read_dir(d)
                .unwrap()
                .flatten()
                .map(|f| std::fs::read(f.path()).unwrap())
                .collect(),
            Err(_) => vec![picture(0), picture(77)],
        };
        let n = Norm {
            order: [2, 1, 0],
            mean: [123.675, 116.28, 103.53],
            std: [58.395, 57.12, 57.375],
            pad: 0.0,
        };
        let (w, h) = (192, 256);
        let (hw, mut sw) = (Decoder::new().unwrap(), jpeg::Decoder::new().unwrap());
        let (gpu, half) = (pinned::<f32>(3 * w * h), pinned::<[u16; 16]>(w * h));
        let (mut cpu, mut cpu_half) = (vec![0.0; 3 * w * h], vec![[0; 16]; w * h]);
        let (mut t_hw, mut t_sw) = (vec![], vec![]);
        for i in 0..200 {
            let j = &pics[i % pics.len()];
            assert!(jpeg::complete(j, 1280, 720));
            assert!(!jpeg::complete(&j[..j.len() / 2], 1280, 720));
            // Some reach beyond the picture.
            let c = Crop {
                x0: 300.3 - 25.0 * (i % 20) as f32,
                y0: 11.7 * (i % 7) as f32 - 20.0,
                step: 1.3 + 0.13 * (i % 11) as f32,
            };
            let turn = [Turn::None, Turn::Right, Turn::Left][i % 3];
            let t = std::time::Instant::now();
            let p = hw.decode(j, 1280, 720).unwrap();
            unsafe { p.crop_to_half(c, turn, w, h, &n, half) }.unwrap();
            t_hw.push(t.elapsed().as_secs_f32() * 1e3);
            unsafe { p.crop_to_chw(c, turn, w, h, &n, gpu) }.unwrap();
            let t = std::time::Instant::now();
            let q = sw.decode(j, 1280, 720).unwrap();
            let q = image::upright((&q, 1280, 720), turn);
            let (across, down) = turn.size(1280, 720);
            image::crop_to_half((&q, across, down), Turn::None, c, w, h, &n, &mut cpu_half);
            t_sw.push(t.elapsed().as_secs_f32() * 1e3);
            image::crop_to_chw((&q, across, down), Turn::None, c, w, h, &n, &mut cpu);
            let d: Vec<_> = gpu
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs() * 58.0)
                .collect();
            let mean = d.iter().sum::<f32>() / d.len() as f32;
            if i < pics.len().min(3) {
                let worst = d.iter().copied().fold(0.0, f32::max);
                eprintln!("difference in grey levels: mean {mean:.2}, worst {worst:.1}");
            }
            assert!(mean < 1.5, "picture {i}: {mean}");
            for k in [0, 777, 30_000, w * h - 1] {
                let (a, b) = (half[k][1], cpu_half[k][1]);
                assert!((from_half(a) - from_half(b)).abs() < 0.3, "{a} {b}");
                assert_eq!(half[k][3..], [0; 13]);
            }
        }
        for (n, mut t) in [("circuit + GPU", t_hw), ("CPU", t_sw)] {
            t.sort_by(f32::total_cmp);
            eprintln!("{n}: median {:.2} ms, p95 {:.2} ms", t[100], t[190]);
        }
        let old = hw.decode(&pics[0], 1280, 720).unwrap();
        let _new = hw.decode(&pics[0], 1280, 720).unwrap();
        let c = Crop {
            x0: 0.0,
            y0: 0.0,
            step: 1.0,
        };
        assert!(unsafe { old.crop_to_chw(c, Turn::None, w, h, &n, gpu) }.is_err());
        assert!(hw.decode(&pics[0], 640, 480).is_err());
        assert!(hw.decode(&pics[0], 1280, 720).is_ok());
        // One that failed badly can be replaced.
        for _ in 0..20 {
            let bad = Decoder::new().unwrap();
            let mut j = pics[0].clone();
            let third = j.len() / 3;
            j[third..].fill(0xff);
            let _ = bad.decode(&j, 1280, 720);
            let _ = bad.decode(&j[..100], 1280, 720);
            drop(bad);
            let p = Decoder::new().unwrap().decode(&pics[0], 1280, 720).unwrap();
            unsafe { p.crop_to_chw(c, Turn::None, w, h, &n, gpu) }.unwrap();
        }
    }

    fn from_half(b: u16) -> f32 {
        let (s, e, m) = (b >> 15, i32::from(b >> 10 & 31), f32::from(b & 1023));
        let v = if e == 0 {
            m * 2f32.powi(-24)
        } else {
            (1.0 + m / 1024.0) * 2f32.powi(e - 15)
        };
        if s == 1 {
            -v
        } else {
            v
        }
    }
}
