//! Safe wrapper around the C++ TensorRT shim.
use anyhow::{bail, Context, Result};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

extern "C" {
    fn fbt_load(path: *const c_char, slots: c_int) -> *mut Raw;
    fn fbt_free(e: *mut Raw);
    fn fbt_error() -> *const c_char;
    fn fbt_io_count(e: *const Raw) -> c_int;
    fn fbt_io_name(e: *const Raw, i: c_int) -> *const c_char;
    fn fbt_io_is_input(e: *const Raw, i: c_int) -> c_int;
    fn fbt_io_ndims(e: *const Raw, i: c_int) -> c_int;
    fn fbt_io_dims(e: *const Raw, i: c_int) -> *const i32;
    fn fbt_io_is_half(e: *const Raw, i: c_int) -> c_int;
    fn fbt_io_bytes(e: *const Raw, i: c_int) -> usize;
    fn fbt_io_host(e: *const Raw, i: c_int, slot: c_int) -> *mut c_void;
    fn fbt_submit(e: *mut Raw, slot: c_int) -> c_int;
    fn fbt_wait(e: *mut Raw, slot: c_int) -> c_int;
}

pub struct Tensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub is_input: bool,
    /// Half floats with 16 channels interleaved per pixel (NVDLA) instead of planar f32.
    pub half: bool,
    /// Pinned host buffers, one per slot.
    ptr: Vec<*mut c_void>,
    bytes: usize,
}

/// Exclusive use of one set of input and output buffers of the engine that created it.
pub struct Slot(usize);

/// A slot whose buffers belong to the GPU until `Engine::wait`.
pub struct Running(usize);

pub struct Engine {
    raw: *mut Raw,
    pub io: Vec<Tensor>,
}

// SAFETY: the shim selects the CUDA device on every call and serialises submissions. Buffers are
// only reachable through `Slot`, which cannot be duplicated and is given up while the GPU runs.
unsafe impl Send for Engine {}
unsafe impl Sync for Engine {}

impl Tensor {
    /// Without buffers, for tests.
    #[cfg(test)]
    pub fn shape(name: &str, dims: &[usize], is_input: bool, half: bool) -> Self {
        Self {
            name: name.into(),
            dims: dims.into(),
            is_input,
            half,
            ptr: vec![],
            bytes: 0,
        }
    }

    /// The slot's buffer and its length in units of `T`, which must be what the engine uses.
    fn view<T>(&self, slot: &Slot, half: bool) -> (*mut T, usize) {
        assert_eq!(self.half, half, "{}: wrong number format", self.name);
        (
            self.ptr[slot.0].cast(),
            self.bytes / std::mem::size_of::<T>(),
        )
    }
}

/// Lets CUDA use as many hardware queues as it can. With the default of 8, inferences on the
/// NVDLA and on the GPU wait for each other. Only works before the first CUDA call.
pub fn separate_queues() {
    if std::env::var_os("CUDA_DEVICE_MAX_CONNECTIONS").is_none() {
        std::env::set_var("CUDA_DEVICE_MAX_CONNECTIONS", "32");
    }
}

impl Engine {
    pub fn load(path: &Path, slots: usize) -> Result<(Self, Vec<Slot>)> {
        let c = CString::new(path.to_str().context("non UTF-8 path")?)?;
        // SAFETY: valid C string; the pointer is checked and released in Drop.
        unsafe {
            let raw = fbt_load(c.as_ptr(), slots as c_int);
            if raw.is_null() {
                bail!("out of memory");
            }
            let mut e = Engine { raw, io: vec![] };
            if let Some(msg) = Self::error() {
                bail!("loading {}: {msg}", path.display());
            }
            for i in 0..fbt_io_count(raw) {
                let n = fbt_io_ndims(raw, i) as usize;
                let dims: Vec<usize> = std::slice::from_raw_parts(fbt_io_dims(raw, i), n)
                    .iter()
                    .map(|&d| d as usize)
                    .collect();
                e.io.push(Tensor {
                    name: CStr::from_ptr(fbt_io_name(raw, i))
                        .to_string_lossy()
                        .into_owned(),
                    half: fbt_io_is_half(raw, i) != 0,
                    bytes: fbt_io_bytes(raw, i),
                    dims,
                    is_input: fbt_io_is_input(raw, i) != 0,
                    ptr: (0..slots)
                        .map(|s| fbt_io_host(raw, i, s as c_int))
                        .collect(),
                });
            }
            Ok((e, (0..slots).map(Slot).collect()))
        }
    }

    /// What went wrong in this thread's last call.
    fn error() -> Option<String> {
        // SAFETY: a thread-local string of the shim, copied before the next call.
        unsafe {
            let p = fbt_error();
            (!p.is_null()).then(|| CStr::from_ptr(p).to_string_lossy().into_owned())
        }
    }

    pub fn input(&self) -> Result<&Tensor> {
        self.io
            .iter()
            .find(|t| t.is_input)
            .context("engine has no input")
    }

    pub fn input_mut<'a>(&'a self, slot: &'a mut Slot) -> &'a mut [f32] {
        let (p, n) = self.input().expect("engine has an input").view(slot, false);
        // SAFETY: `n` floats owned by self; &mut Slot guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(p, n) }
    }

    /// Like `input_mut`, for half inputs of up to 16 channels: one element per pixel.
    pub fn input_half<'a>(&'a self, slot: &'a mut Slot) -> &'a mut [[u16; 16]] {
        let (p, n) = self.input().expect("engine has an input").view(slot, true);
        // SAFETY: as above; the buffer holds whole pixels of 16 halves.
        unsafe { std::slice::from_raw_parts_mut(p, n) }
    }

    /// Results of the slot's last inference.
    pub fn data<'a>(&'a self, t: &'a Tensor, slot: &'a Slot) -> &'a [f32] {
        let (p, n) = t.view(slot, false);
        // SAFETY: `n` floats owned by self; holding a Slot means that the GPU is done with it.
        unsafe { std::slice::from_raw_parts(p, n) }
    }

    pub fn data_half<'a>(&'a self, t: &'a Tensor, slot: &'a Slot) -> &'a [u16] {
        let (p, n) = t.view(slot, true);
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts(p, n) }
    }

    pub fn only_output(&self) -> Result<&Tensor> {
        let mut o = self.io.iter().filter(|t| !t.is_input);
        match (o.next(), o.next()) {
            (Some(t), None) => Ok(t),
            _ => bail!("engine does not have exactly one output"),
        }
    }

    pub fn output(&self, name: &str) -> Result<&Tensor> {
        self.io
            .iter()
            .find(|t| !t.is_input && t.name == name)
            .with_context(|| format!("engine has no output {name:?}"))
    }

    /// Queues an inference behind those already submitted.
    pub fn submit(&self, slot: Slot) -> Result<Running> {
        // SAFETY: raw is valid and the shim serialises submissions.
        if unsafe { fbt_submit(self.raw, slot.0 as c_int) } != 0 {
            bail!("inference: {}", Self::error().unwrap_or_default());
        }
        Ok(Running(slot.0))
    }

    /// Sleeps until the inference is finished.
    pub fn wait(&self, run: Running) -> Result<Slot> {
        // SAFETY: raw is valid; waiting for an event is thread-safe.
        if unsafe { fbt_wait(self.raw, run.0 as c_int) } != 0 {
            bail!("inference: {}", Self::error().unwrap_or_default());
        }
        Ok(Slot(run.0))
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: created by fbt_load, freed exactly once.
        unsafe { fbt_free(self.raw) }
    }
}
