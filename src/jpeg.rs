//! JPEG decoding with libjpeg-turbo.
use anyhow::{bail, ensure, Result};
use std::ffi::c_int;
use std::sync::Mutex;

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

extern "C" {
    fn fbt_jpeg_new() -> *mut Raw;
    fn fbt_jpeg_free(j: *mut Raw);
    fn fbt_jpeg_decode(
        j: *mut Raw,
        data: *const u8,
        len: usize,
        out: *mut u8,
        w: c_int,
        h: c_int,
    ) -> c_int;
}

/// Pixels whose memory is used again for a later picture. Getting the memory for a picture from the
/// system takes longer than decoding it.
#[derive(Debug, PartialEq)]
pub struct Pixels(Vec<u8>);

static SPARE: Mutex<Vec<Vec<u8>>> = Mutex::new(vec![]);
const MAX_SPARE: usize = 8;

impl Pixels {
    /// The contents are arbitrary.
    fn take(size: usize) -> Self {
        let mut spare = SPARE.lock().unwrap();
        let old = spare.iter().position(|v| v.len() == size);
        Self(old.map_or_else(|| vec![0; size], |i| spare.swap_remove(i)))
    }
}

impl From<Vec<u8>> for Pixels {
    fn from(v: Vec<u8>) -> Self {
        Self(v)
    }
}

impl std::ops::Deref for Pixels {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for Pixels {
    fn drop(&mut self) {
        let mut spare = SPARE.lock().unwrap();
        if spare.len() < MAX_SPARE {
            spare.push(std::mem::take(&mut self.0));
        }
    }
}

/// Threads for one picture.
const STRIPS: usize = 3;

pub struct Decoder([One; STRIPS]);

struct One(*mut Raw);

// SAFETY: the decoder state is plain memory, used by one thread at a time (&mut self).
unsafe impl Send for One {}

impl One {
    fn new() -> Result<Self> {
        // SAFETY: no arguments; null means out of memory.
        let j = unsafe { fbt_jpeg_new() };
        ensure!(!j.is_null(), "out of memory");
        Ok(Self(j))
    }

    /// Writes all of `out`, w * h * 4 bytes, unless it fails.
    fn decode(&mut self, jpeg: &[u8], w: usize, h: usize, out: &mut [u8]) -> Result<()> {
        assert_eq!(out.len(), w * h * 4);
        // SAFETY: `out` has room for the w * h * 4 bytes the shim writes.
        let r = unsafe {
            fbt_jpeg_decode(
                self.0,
                jpeg.as_ptr(),
                jpeg.len(),
                out.as_mut_ptr(),
                w as c_int,
                h as c_int,
            )
        };
        match r {
            0 => Ok(()),
            -2 => bail!("JPEG is not {w}x{h}"),
            -3 => bail!("JPEG is cut off"),
            _ => bail!("not a valid JPEG"),
        }
    }
}

impl Drop for One {
    fn drop(&mut self) {
        // SAFETY: created by fbt_jpeg_new, freed exactly once.
        unsafe { fbt_jpeg_free(self.0) }
    }
}

impl Decoder {
    pub fn new() -> Result<Self> {
        Ok(Self([One::new()?, One::new()?, One::new()?]))
    }

    /// Tightly packed BGRx. Fails on damaged pictures and on any other size than w x h.
    pub fn decode(&mut self, jpeg: &[u8], w: usize, h: usize) -> Result<Pixels> {
        let mut out = Pixels::take(w * h * 4);
        let Some(strips) = split(jpeg, w, h, STRIPS) else {
            self.0[0].decode(jpeg, w, h, &mut out.0)?;
            return Ok(out);
        };
        std::thread::scope(|sc| {
            let mut rest = &mut out.0[..];
            let mut running = vec![];
            for (one, (jpeg, rows)) in self.0.iter_mut().zip(&strips) {
                let (part, after) = std::mem::take(&mut rest).split_at_mut(w * rows * 4);
                rest = after;
                running.push(sc.spawn(move || one.decode(jpeg, w, *rows, part)));
            }
            running
                .into_iter()
                .try_for_each(|r| r.join().expect("decoder thread"))
        })?;
        Ok(out)
    }
}

/// Where the parts of a picture are that has a restart marker after every row of blocks.
struct Layout {
    height_at: usize,
    /// End of the headers.
    data: usize,
    /// Height of a row of blocks.
    down: usize,
    starts: Vec<usize>,
    end: usize,
}

/// Whether this is a w x h picture with all of its rows. False also for unusual pictures.
pub fn complete(jpeg: &[u8], w: usize, h: usize) -> bool {
    layout(jpeg, w, h).is_some()
}

/// None if anything is unusual or damaged.
fn layout(jpeg: &[u8], w: usize, h: usize) -> Option<Layout> {
    let word = |i: usize| Some(usize::from(*jpeg.get(i)?) << 8 | usize::from(*jpeg.get(i + 1)?));
    let (mut at, mut frame, mut interval) = (2, None, 0);
    let data = loop {
        if *jpeg.get(at)? != 0xff {
            return None;
        }
        let (kind, len) = (*jpeg.get(at + 1)?, word(at + 2)?);
        match kind {
            0xc0 => {
                if (word(at + 5)?, word(at + 7)?) != (h, w) {
                    return None;
                }
                let of = |c: usize| jpeg.get(at + 11 + 3 * c).copied();
                let parts = usize::from(*jpeg.get(at + 9)?);
                let s = (0..parts).map(of).collect::<Option<Vec<_>>>()?;
                let across = s.iter().map(|s| s >> 4).max()?;
                let down = s.iter().map(|s| s & 15).max()?;
                frame = Some((at + 5, 8 * usize::from(across), 8 * usize::from(down)));
            }
            // Progressive and other rare kinds.
            0xc1..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcf => return None,
            0xdd => interval = word(at + 4)?,
            0xda => break at + 2 + len,
            _ => {}
        }
        at += 2 + len;
    };
    let (height_at, across, down) = frame?;
    if across == 0 || down == 0 || interval != w.div_ceil(across) {
        return None;
    }
    // Where each row of blocks starts, and where the last one ends.
    let (mut starts, mut i) = (vec![data], data);
    let end = loop {
        i += jpeg.get(i..)?.iter().position(|b| *b == 0xff)?;
        match *jpeg.get(i + 1)? {
            0 => i += 2,
            0xff => i += 1,
            m @ 0xd0..=0xd7 if usize::from(m & 7) == (starts.len() - 1) % 8 => {
                i += 2;
                starts.push(i);
            }
            0xd9 => break i,
            _ => return None,
        }
    };
    (starts.len() == h.div_ceil(down)).then_some(Layout {
        height_at,
        data,
        down,
        starts,
        end,
    })
}

/// Cuts a picture into up to `n` pictures below each other, with their heights. Only possible if
/// it has a restart marker after every row of blocks, as those of many USB cameras have. None if
/// anything is unusual or damaged; decoding it as a whole then tells what is wrong.
fn split(jpeg: &[u8], w: usize, h: usize, n: usize) -> Option<Vec<(Vec<u8>, usize)>> {
    let Layout {
        height_at,
        data,
        down,
        starts,
        end,
    } = layout(jpeg, w, h)?;
    let rows = starts.len();
    // Markers count from 0 to 7 again and again, and each part has to start with 0.
    let step = rows.div_ceil(n).next_multiple_of(8);
    let cut = |first: usize| {
        let last = (first + step).min(rows);
        let high = (last * down).min(h) - first * down;
        let to = if last == rows { end } else { starts[last] - 2 };
        let mut part = Vec::with_capacity(data + to - starts[first] + 2);
        part.extend_from_slice(&jpeg[..data]);
        part[height_at..height_at + 2].copy_from_slice(&(high as u16).to_be_bytes());
        part.extend_from_slice(&jpeg[starts[first]..to]);
        part.extend_from_slice(&[0xff, 0xd9]);
        (part, high)
    };
    Some((0..rows).step_by(step).map(cut).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture() -> (Vec<u8>, Vec<u8>) {
        let bgrx: Vec<u8> = (0..64 * 48)
            .flat_map(|i| [(i % 64 * 4) as u8, (i / 64 * 5) as u8, 90, 255])
            .collect();
        let mut jpg = vec![];
        jpeg_encoder::Encoder::new(&mut jpg, 95)
            .encode(&bgrx, 64, 48, jpeg_encoder::ColorType::Bgra)
            .unwrap();
        (bgrx, jpg)
    }

    #[test]
    fn decodes_to_bgrx() {
        let (want, jpg) = picture();
        let mut d = Decoder::new().unwrap();
        // The decoder is reused for every camera picture.
        for _ in 0..2 {
            let got = d.decode(&jpg, 64, 48).unwrap();
            let worst = want
                .chunks(4)
                .zip(got.chunks(4))
                .flat_map(|(a, b)| (0..3).map(|k| a[k].abs_diff(b[k])))
                .max();
            assert!(worst.unwrap() < 12, "{worst:?}");
        }
    }

    #[test]
    fn rejects_damage_and_recovers() {
        let (_, jpg) = picture();
        let mut d = Decoder::new().unwrap();
        assert!(d.decode(&jpg[..jpg.len() / 2], 64, 48).is_err());
        assert!(d.decode(b"not a jpeg", 64, 48).is_err());
        assert!(d.decode(&[], 64, 48).is_err());
        assert!(d.decode(&jpg, 32, 48).is_err());
        assert!(d.decode(&jpg, 64, 48).is_ok());
    }

    /// Motion JPEG cameras leave out the standard Huffman tables.
    #[test]
    fn decodes_without_huffman_tables() {
        let (_, jpg) = picture();
        let (mut out, mut i) = (jpg[..2].to_vec(), 2);
        while jpg[i + 1] != 0xda {
            let end = i + 2 + u16::from_be_bytes([jpg[i + 2], jpg[i + 3]]) as usize;
            if jpg[i + 1] != 0xc4 {
                out.extend_from_slice(&jpg[i..end]);
            }
            i = end;
        }
        out.extend_from_slice(&jpg[i..]);
        assert!(out.len() < jpg.len());
        let mut d = Decoder::new().unwrap();
        assert_eq!(
            d.decode(&out, 64, 48).unwrap(),
            d.decode(&jpg, 64, 48).unwrap()
        );
    }

    /// Real pictures of a camera: FBT_JPEG is a directory.
    #[test]
    #[ignore]
    fn strips_equal_the_whole() {
        let mut d = Decoder::new().unwrap();
        let dir = std::fs::read_dir(std::env::var("FBT_JPEG").unwrap()).unwrap();
        let (mut whole, mut strips, mut n) = (0.0, 0.0, 0);
        for f in dir.flatten().step_by(12) {
            let jpg = std::fs::read(f.path()).unwrap();
            assert_eq!(split(&jpg, 1280, 720, STRIPS).unwrap().len(), STRIPS);
            let mut want = vec![0; 1280 * 720 * 4];
            let t = std::time::Instant::now();
            d.0[0].decode(&jpg, 1280, 720, &mut want).unwrap();
            whole += t.elapsed().as_secs_f32() * 1e3;
            let t = std::time::Instant::now();
            let got = d.decode(&jpg, 1280, 720).unwrap();
            strips += t.elapsed().as_secs_f32() * 1e3;
            assert!(got[..] == want[..]);
            assert!(d.decode(&jpg[..jpg.len() / 2], 1280, 720).is_err());
            n += 1;
        }
        let n = n as f32;
        eprintln!("whole {:.1} ms, strips {:.1} ms", whole / n, strips / n);
    }
}
