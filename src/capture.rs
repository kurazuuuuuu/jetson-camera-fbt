//! GStreamer frame source (file, V4L2 or CSI camera) delivering BGRx frames.
use crate::image::{self, Crop, Norm, Turn};
use crate::{hwjpeg, jpeg};
use anyhow::{bail, ensure, Context, Result};
use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app::{AppSink, AppSinkCallbacks};
use gstreamer_video::{VideoFrameExt, VideoFrameRef, VideoInfo};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub struct Frame {
    /// Size of the upright picture. Crops and keypoints refer to it.
    pub w: usize,
    pub h: usize,
    /// What makes the camera's picture upright. `data` and `jpeg` are as the camera sent them.
    pub turn: Turn,
    pub data: Data,
    /// Presentation time in seconds.
    pub t: f64,
    /// When the picture reached this machine, before decoding it or waiting for the GPU.
    pub at: Instant,
    /// The picture as the camera sent it, if it sent a JPEG.
    pub jpeg: Option<Vec<u8>>,
}

pub enum Data {
    /// Tightly packed BGRx.
    Pixels(jpeg::Pixels),
    Circuit(hwjpeg::Picture),
}

impl Frame {
    /// Width and height as the camera sent it.
    pub fn sent(&self) -> (usize, usize) {
        self.turn.size(self.w, self.h)
    }

    /// Hands the pixels to `f` as the camera sent them, decoding them on the CPU if they are not in its memory.
    pub fn with_pixels<R>(&self, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        if let Data::Pixels(p) = &self.data {
            return Ok(f(p));
        }
        let j = self.jpeg.as_ref().context("the JPEG was not kept")?;
        let (w, h) = self.sent();
        Ok(f(&jpeg::Decoder::new()?.decode(j, w, h)?))
    }

    /// The same, made upright.
    fn with_upright<R>(&self, f: impl FnOnce(image::Picture) -> R) -> Result<R> {
        let (w, h) = self.sent();
        self.with_pixels(|p| match self.turn {
            Turn::None => f((p, w, h)),
            t => f((&image::upright((p, w, h), t), self.w, self.h)),
        })
    }

    /// The input of a network with floats; `out` is a buffer of its engine.
    pub fn crop_to_chw(
        &self,
        c: Crop,
        w: usize,
        h: usize,
        n: &Norm,
        out: &mut [f32],
    ) -> Result<()> {
        if let Data::Circuit(p) = &self.data {
            // SAFETY: a buffer of an engine is pinned.
            match unsafe { p.crop_to_chw(c, self.turn, w, h, n, out) } {
                Ok(()) => return Ok(()),
                Err(e) => {
                    FALLBACKS.fetch_add(1, Relaxed);
                    eprintln!("using the CPU for this picture: {e:#}");
                }
            }
        }
        let r = self.with_upright(|p| image::crop_to_chw(p, c, w, h, n, out));
        self.or_blank(r, out, 0.0)
    }

    /// The input of a network with halves; `out` is a buffer of its engine.
    pub fn crop_to_half(
        &self,
        c: Crop,
        w: usize,
        h: usize,
        n: &Norm,
        out: &mut [[u16; 16]],
    ) -> Result<()> {
        if let Data::Circuit(p) = &self.data {
            // SAFETY: as above.
            match unsafe { p.crop_to_half(c, self.turn, w, h, n, out) } {
                Ok(()) => return Ok(()),
                Err(e) => {
                    FALLBACKS.fetch_add(1, Relaxed);
                    eprintln!("using the CPU for this picture: {e:#}");
                }
            }
        }
        let r = self.with_upright(|p| image::crop_to_half(p, c, w, h, n, out));
        self.or_blank(r, out, [0; 16])
    }

    /// The circuit does not notice damaged pictures, but the CPU does. One of them is no reason to
    /// end; nobody will be found in it.
    fn or_blank<T: Copy>(&self, r: Result<()>, out: &mut [T], blank: T) -> Result<()> {
        match (r, &self.data) {
            (Err(e), Data::Circuit(_)) => {
                eprintln!("damaged picture: {e:#}");
                out.fill(blank);
                Ok(())
            }
            (r, _) => r,
        }
    }
}

/// The newest picture of a live source, still compressed if the camera sends JPEG.
#[derive(Default)]
struct Newest {
    slot: Mutex<(Option<(Instant, gst::Sample)>, bool)>,
    changed: Condvar,
}

impl Newest {
    /// Runs on the streaming thread for every picture, used or not.
    fn put(&self, s: gst::Sample) {
        let old = self.slot.lock().unwrap().0.replace((Instant::now(), s));
        self.changed.notify_one();
        drop(old);
    }

    fn end(&self) {
        self.slot.lock().unwrap().1 = true;
        self.changed.notify_one();
    }

    /// Waits for a picture that was not taken yet. None after the end of the stream, or if the
    /// camera falls silent, as it can when it is unplugged.
    fn take(&self) -> Option<(Instant, gst::Sample)> {
        let l = self.slot.lock().unwrap();
        let wait = |l: &mut (Option<_>, bool)| l.0.is_none() && !l.1;
        let got = self
            .changed
            .wait_timeout_while(l, SILENT, wait)
            .unwrap()
            .0
             .0
            .take();
        got
    }
}

const SILENT: Duration = Duration::from_secs(3);

/// A camera that was plugged in again can come back under another number.
fn device(input: &str) -> String {
    if !input.starts_with("/dev/video") || std::path::Path::new(input).exists() {
        return input.into();
    }
    let found = std::fs::read_dir("/dev/v4l/by-id").ok().and_then(|d| {
        d.flatten()
            .map(|e| e.path())
            .filter(|p| p.to_string_lossy().ends_with("index0"))
            .min()
            .and_then(|p| p.canonicalize().ok())
    });
    found.map_or(input.into(), |p| p.to_string_lossy().into_owned())
}

/// The JPEG circuit, with a new decoder after every failure: it fails now and then for no visible
/// reason, and a new one works again.
pub struct Circuit {
    dec: Option<hwjpeg::Decoder>,
    errors: u32,
    /// Pictures since the last failure.
    good: u32,
    /// When to try again after giving up.
    retry: Instant,
    /// Unusual pictures in a row; None once that was reported.
    unusual: Option<u32>,
}

impl Circuit {
    /// Failures before the CPU takes over for a while. They are forgotten after some good pictures.
    const MAX_ERRORS: u32 = 10;
    const FORGET: u32 = 100;
    const PAUSE: Duration = Duration::from_secs(60);

    pub fn new() -> Self {
        Self {
            dec: None,
            errors: 0,
            good: 0,
            retry: Instant::now(),
            unusual: Some(0),
        }
    }

    /// None if the CPU has to do it.
    fn decode(&mut self, jpeg: &[u8], w: usize, h: usize) -> Option<hwjpeg::Picture> {
        if !jpeg::complete(jpeg, w, h) {
            self.unusual = self.unusual.and_then(|n| {
                if n < 30 {
                    return Some(n + 1);
                }
                eprintln!("the JPEG circuit cannot be used for this camera's kind of JPEG");
                None
            });
            return None;
        }
        self.unusual = self.unusual.map(|_| 0);
        if self.dec.is_none() {
            if Instant::now() < self.retry {
                return None;
            }
            match hwjpeg::Decoder::new() {
                Ok(d) => self.dec = Some(d),
                Err(e) => {
                    self.give_up(format!("{e:#}"));
                    return None;
                }
            }
        }
        match self.dec.as_ref()?.decode(jpeg, w, h) {
            Ok(p) => {
                self.good += 1;
                if self.good >= Self::FORGET {
                    (self.good, self.errors) = (0, 0);
                }
                Some(p)
            }
            Err(e) => {
                eprintln!("using the CPU for this picture: {e:#}");
                self.dec = None;
                self.good = 0;
                self.errors += 1;
                if self.errors > Self::MAX_ERRORS {
                    self.give_up("too many failures".into());
                }
                None
            }
        }
    }

    fn give_up(&mut self, why: String) {
        eprintln!(
            "decoding JPEG on the CPU for {} s: {why}",
            Self::PAUSE.as_secs()
        );
        self.errors = 0;
        self.retry = Instant::now() + Self::PAUSE;
    }
}

/// Whether the input is a camera and not a file.
pub fn is_live(input: &str) -> bool {
    ["/dev/video", "csi:", "gst:"]
        .iter()
        .any(|p| input.starts_with(p))
}

pub struct Capture {
    pipeline: gst::Element,
    sink: AppSink,
    /// Live sources only.
    newest: Option<Arc<Newest>>,
    jpeg: jpeg::Decoder,
    /// Tried first if there is one.
    pub circuit: Option<Circuit>,
    pub turn: Turn,
}

/// How often the CPU had to cut out a part of a picture that the circuit had decoded.
pub static FALLBACKS: AtomicU32 = AtomicU32::new(0);

/// Damaged pictures in a row before the camera counts as broken.
const MAX_BAD: usize = 100;

fn source_desc(input: &str, w: u32, h: u32, fps: Option<u32>) -> String {
    let rate = fps.map_or(String::new(), |f| format!(",framerate={f}/1"));
    if let Some(id) = input.strip_prefix("csi:") {
        format!("nvarguscamerasrc sensor-id={id} ! video/x-raw(memory:NVMM),width={w},height={h}{rate} ! nvvidconv")
    } else if input.starts_with("/dev/video") {
        // nvv4l2decoder and nvjpegdec both fail on common UVC cameras, so `next` decodes on the
        // CPU, and only the pictures that are used.
        format!("v4l2src device={input} ! image/jpeg,width={w},height={h}{rate}")
    } else if let Some(p) = input.strip_prefix("gst:") {
        p.to_string()
    } else {
        format!("filesrc location=\"{input}\" ! decodebin ! nvvidconv")
    }
}

impl Capture {
    /// Live sources keep only the newest frame; files deliver every frame.
    pub fn open(input: &str, w: u32, h: u32, fps: Option<u32>, realtime: bool) -> Result<Self> {
        gst::init()?;
        let input = &device(input);
        let live = is_live(input);
        let desc = format!(
            "{} ! capsfilter caps=\"image/jpeg; video/x-raw,format=BGRx\" ! appsink name=sink sync={realtime} max-buffers={} drop={live}",
            source_desc(input, w, h, fps),
            if live { 1 } else { 4 },
        );
        let pipeline = gst::parse::launch(&desc).with_context(|| format!("pipeline: {desc}"))?;
        let sink = pipeline
            .downcast_ref::<gst::Bin>()
            .and_then(|b| b.by_name("sink"))
            .and_then(|e| e.downcast::<AppSink>().ok())
            .context("appsink missing")?;
        let newest = live.then(|| {
            let n = Arc::new(Newest::default());
            let (put, end) = (n.clone(), n.clone());
            sink.set_callbacks(
                AppSinkCallbacks::builder()
                    .new_sample(move |s| {
                        put.put(s.pull_sample().map_err(|_| gst::FlowError::Eos)?);
                        Ok(gst::FlowSuccess::Ok)
                    })
                    .eos(move |_| end.end())
                    .build(),
            );
            n
        });
        pipeline
            .set_state(gst::State::Playing)
            .context("starting pipeline")?;
        Ok(Self {
            pipeline,
            sink,
            newest,
            jpeg: jpeg::Decoder::new()?,
            circuit: None,
            turn: Turn::None,
        })
    }

    /// Next frame, or None at end of stream. Live sources skip to the newest one, and wait if
    /// that was returned already.
    pub fn next(&mut self) -> Result<Option<Frame>> {
        let turn = self.turn;
        Ok(self.take()?.map(|f| {
            let (w, h) = turn.size(f.w, f.h);
            Frame { w, h, turn, ..f }
        }))
    }

    fn take(&mut self) -> Result<Option<Frame>> {
        for _ in 0..MAX_BAD {
            let got = match &self.newest {
                Some(n) => n.take(),
                None => self.sink.pull_sample().ok().map(|s| (Instant::now(), s)),
            };
            let Some((at, sample)) = got else {
                let bus = self.pipeline.bus().context("no bus")?;
                if let Some(m) = bus.pop_filtered(&[gst::MessageType::Error]) {
                    if let gst::MessageView::Error(e) = m.view() {
                        bail!("capture: {} ({:?})", e.error(), e.debug());
                    }
                }
                return Ok(None);
            };
            let caps = sample.caps().context("no caps")?;
            let kind = caps.structure(0).context("no caps")?;
            if kind.name() != "image/jpeg" {
                return Self::raw(&sample, at).map(Some);
            }
            let (w, h) = (kind.get::<i32>("width")?, kind.get::<i32>("height")?);
            ensure!(w > 0 && h > 0, "camera reports {w}x{h}");
            let (w, h) = (w as usize, h as usize);
            let buf = sample.buffer().context("no buffer")?;
            let t = seconds(buf);
            // USB cameras send a damaged picture now and then; the next one is close behind.
            let map = buf.map_readable()?;
            if let Some(p) = self.circuit.as_mut().and_then(|c| c.decode(&map, w, h)) {
                return Ok(Some(Frame {
                    w,
                    h,
                    turn: Turn::None,
                    data: Data::Circuit(p),
                    t,
                    at,
                    jpeg: Some(map.to_vec()),
                }));
            }
            match self.jpeg.decode(&map, w, h) {
                Ok(data) => {
                    return Ok(Some(Frame {
                        w,
                        h,
                        turn: Turn::None,
                        data: Data::Pixels(data),
                        t,
                        at,
                        jpeg: Some(map.to_vec()),
                    }));
                }
                Err(e) => eprintln!("camera picture skipped: {e:#}"),
            }
        }
        bail!("camera sends only damaged pictures")
    }

    fn raw(sample: &gst::Sample, at: Instant) -> Result<Frame> {
        let info = VideoInfo::from_caps(sample.caps().context("no caps")?)?;
        let buf = sample.buffer().context("no buffer")?;
        let t = seconds(buf);
        let vf = VideoFrameRef::from_buffer_ref_readable(buf, &info)?;
        let (w, h) = (info.width() as usize, info.height() as usize);
        let stride = vf.plane_stride()[0] as usize;
        let src = vf.plane_data(0)?;
        let mut data = Vec::with_capacity(w * h * 4);
        for row in src.chunks(stride).take(h) {
            data.extend_from_slice(&row[..w * 4]);
        }
        Ok(Frame {
            w,
            h,
            turn: Turn::None,
            data: Data::Pixels(data.into()),
            t,
            at,
            jpeg: None,
        })
    }
}

fn seconds(b: &gst::BufferRef) -> f64 {
    b.pts().map_or(0.0, |p| p.nseconds() as f64 * 1e-9)
}

impl Drop for Capture {
    fn drop(&mut self) {
        let _ = self.pipeline.set_state(gst::State::Null);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera-like source without hardware: numbered JPEGs at 120 per second.
    fn camera(n: u32) -> Capture {
        let desc = format!("gst:videotestsrc is-live=true num-buffers={n} ! video/x-raw,width=320,height=240,framerate=120/1 ! jpegenc ! image/jpeg");
        Capture::open(&desc, 0, 0, None, false).unwrap()
    }

    #[test]
    fn live_source_skips_to_the_newest_picture() {
        let mut c = camera(120);
        for _ in 0..10 {
            // Several pictures pass, but only the newest may be left.
            std::thread::sleep(std::time::Duration::from_millis(40));
            let asked = Instant::now();
            let old = c.next().unwrap().unwrap();
            assert_eq!(old.with_pixels(|p| p.len()).unwrap(), 320 * 240 * 4);
            let new = c.next().unwrap().unwrap();
            assert!(new.at >= asked && new.t > old.t);
        }
        while c.next().unwrap().is_some() {}
    }

    #[test]
    fn files_are_not_cameras() {
        assert!(is_live("/dev/video1") && is_live("csi:0"));
        assert!(!is_live("/dev/shm/a.mp4") && !is_live("a.mp4"));
    }

    /// Needs the Jetson.
    #[test]
    #[ignore]
    fn circuit_recovers_from_failures() {
        let encode = |kind, bytes: usize| {
            let mut out = vec![];
            let mut e = jpeg_encoder::Encoder::new(&mut out, 90);
            e.set_sampling_factor(jpeg_encoder::SamplingFactor::F_2_1);
            e.set_restart_interval(if bytes == 1 { 160 } else { 80 });
            let data: Vec<u8> = (0..1280 * 720 * bytes).map(|i| (i / 999) as u8).collect();
            e.encode(&data, 1280, 720, kind).unwrap();
            out
        };
        let good = encode(jpeg_encoder::ColorType::Rgb, 3);
        // Complete, but the circuit's output is not of the expected kind.
        let grey = encode(jpeg_encoder::ColorType::Luma, 1);
        assert!(jpeg::complete(&good, 1280, 720) && jpeg::complete(&grey, 1280, 720));
        let mut c = Circuit::new();
        for _ in 0..3 {
            assert!(c.decode(&good, 1280, 720).is_some());
            assert!(c.decode(&grey, 1280, 720).is_none());
        }
        assert!(c.decode(&good[..good.len() / 2], 1280, 720).is_none());
        // Failures far apart never add up.
        for _ in 0..15 {
            assert!(c.decode(&grey, 1280, 720).is_none());
            assert!((0..=Circuit::FORGET).all(|_| c.decode(&good, 1280, 720).is_some()));
        }
        // Too many: the CPU takes over, but not for ever.
        for _ in 0..=Circuit::MAX_ERRORS {
            c.decode(&grey, 1280, 720);
        }
        assert!(c.decode(&good, 1280, 720).is_none());
        c.retry = Instant::now();
        assert!(c.decode(&good, 1280, 720).is_some());
        // An old picture is gone from the circuit; the CPU takes over for it.
        let old = c.decode(&good, 1280, 720).unwrap();
        c.decode(&good, 1280, 720).unwrap();
        let mut f = Frame {
            w: 1280,
            h: 720,
            turn: Turn::None,
            data: Data::Circuit(old),
            t: 0.0,
            at: Instant::now(),
            jpeg: Some(good.clone()),
        };
        let n = Norm {
            order: [2, 1, 0],
            mean: [0.0; 3],
            std: [1.0; 3],
            pad: 0.0,
        };
        let at = Crop {
            x0: 9.0,
            y0: 9.0,
            step: 2.0,
        };
        let mut out = vec![-1.0; 3 * 64 * 64];
        f.crop_to_chw(at, 64, 64, &n, &mut out).unwrap();
        assert!(out.iter().any(|v| *v > 50.0));
        // Nor can the CPU decode this one, which is no reason to fail.
        f.jpeg = Some(good[..good.len() / 2].to_vec());
        f.crop_to_chw(at, 64, 64, &n, &mut out).unwrap();
        assert!(out.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn same_picture_is_not_returned_twice() {
        let mut c = camera(20);
        let mut last = f64::MIN;
        while let Some(f) = c.next().unwrap() {
            assert!(f.t > last);
            last = f.t;
        }
    }
}
