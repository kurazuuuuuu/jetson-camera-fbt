//! Attention head of the NVDLA pose network, which runs on the CPU. See shim/head.cpp.
use anyhow::{bail, Context, Result};
use std::ffi::{c_char, c_int, CString};
use std::path::Path;

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

extern "C" {
    fn fbt_head_load(path: *const c_char, cells: c_int, nx: c_int, ny: c_int) -> *mut Raw;
    fn fbt_head_free(h: *mut Raw);
    fn fbt_head_run(h: *const Raw, input: *const u16, x: *mut f32, y: *mut f32);
}

/// Channels of the network's output, which are padded to 32.
pub const CHANNELS: usize = 26;
/// Keypoints of the result: body and feet, in RTMW3D's order.
pub const KPTS: usize = 23;

pub struct Head {
    raw: *mut Raw,
    cells: usize,
    nx: usize,
    ny: usize,
}

// SAFETY: the weights are only read after loading.
unsafe impl Send for Head {}
unsafe impl Sync for Head {}

impl Head {
    /// `cells` is the size of the feature map, `nx` and `ny` the bins of the result.
    pub fn load(path: &Path, cells: usize, nx: usize, ny: usize) -> Result<Self> {
        let c = CString::new(path.to_str().context("non UTF-8 path")?)?;
        // SAFETY: valid C string; the result is freed in Drop.
        let raw = unsafe { fbt_head_load(c.as_ptr(), cells as c_int, nx as c_int, ny as c_int) };
        if raw.is_null() {
            bail!("{} is missing or does not fit the engine", path.display());
        }
        Ok(Self { raw, cells, nx, ny })
    }

    /// Rows of `nx` and of `ny` bins for each keypoint.
    pub fn run(&self, input: &[u16]) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(input.len(), CHANNELS.next_multiple_of(16) * self.cells);
        let (mut x, mut y) = (vec![0.0; KPTS * self.nx], vec![0.0; KPTS * self.ny]);
        // SAFETY: the shim reads and writes exactly these lengths.
        unsafe { fbt_head_run(self.raw, input.as_ptr(), x.as_mut_ptr(), y.as_mut_ptr()) };
        (x, y)
    }
}

impl Drop for Head {
    fn drop(&mut self) {
        // SAFETY: created by fbt_head_load, freed exactly once.
        unsafe { fbt_head_free(self.raw) }
    }
}
