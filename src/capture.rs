//! GStreamer frame source (file, V4L2 or CSI camera) delivering BGRx frames.
use crate::jpeg;
use anyhow::{bail, ensure, Context, Result};
use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app::{AppSink, AppSinkCallbacks};
use gstreamer_video::{VideoFrameExt, VideoFrameRef, VideoInfo};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub struct Frame {
    pub w: usize,
    pub h: usize,
    /// Tightly packed BGRx.
    pub data: jpeg::Pixels,
    /// Presentation time in seconds.
    pub t: f64,
    /// When the picture reached this machine, before decoding it or waiting for the GPU.
    pub at: Instant,
    /// The picture as the camera sent it, if `keep_jpeg` is set.
    pub jpeg: Option<Vec<u8>>,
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

pub struct Capture {
    pipeline: gst::Element,
    sink: AppSink,
    /// Live sources only.
    newest: Option<Arc<Newest>>,
    jpeg: jpeg::Decoder,
    pub keep_jpeg: bool,
}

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
        let live =
            input.starts_with("/dev/") || input.starts_with("csi:") || input.starts_with("gst:");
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
            keep_jpeg: false,
        })
    }

    /// Next frame, or None at end of stream. Live sources skip to the newest one, and wait if
    /// that was returned already.
    pub fn next(&mut self) -> Result<Option<Frame>> {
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
            match self.jpeg.decode(&map, w, h) {
                Ok(data) => {
                    let jpeg = self.keep_jpeg.then(|| map.to_vec());
                    return Ok(Some(Frame {
                        w,
                        h,
                        data,
                        t,
                        at,
                        jpeg,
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
            data: data.into(),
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
            assert_eq!(old.data.len(), 320 * 240 * 4);
            let new = c.next().unwrap().unwrap();
            assert!(new.at >= asked && new.t > old.t);
        }
        while c.next().unwrap().is_some() {}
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
