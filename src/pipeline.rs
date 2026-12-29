//! Overlaps picture preparation with inference.
//!
//! capture thread: wait, decode, crop -> queue thread: hand to the GPU -> main thread: result
//!
//! The next picture is prepared while the GPU still works on the previous one. Queueing has its
//! own thread because telling the GPU about every layer takes several ms of CPU time. The number
//! of slots limits how many pictures are under way, and `Pace` starts each one as late as
//! possible, so that it reaches the GPU just in time instead of ageing in front of it.
//!
//! With two slots the crop comes from the pose two pictures back instead of one, with three from
//! three back.
use crate::capture::Frame;
use crate::detect::{Box4, Detector};
use crate::image::Crop;
use crate::pose::{Pending, PoseNet};
use crate::trt::Slot;
use anyhow::Result;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub enum Work {
    Pose(Pending),
    /// Nobody in the picture.
    Nobody(Slot),
}

/// A picture on its way to the main thread, in capture order.
pub struct Job {
    pub frame: Frame,
    pub work: Work,
    /// From the picture's arrival, or from when there was time for it, to handing it to the GPU,
    /// without the detector.
    pub prep: Duration,
    pub detect: Option<Duration>,
    seq: u64,
}

impl Job {
    /// What to send back once the picture is done with.
    pub fn reply(&self) -> Reply {
        Reply {
            slot: None,
            seq: self.seq,
            gpu: None,
            bbox: None,
        }
    }
}

pub struct Reply {
    pub slot: Option<Slot>,
    /// When the pose was ready, and how long the GPU worked on it.
    pub gpu: Option<(Instant, Duration)>,
    /// Where the person is now, if found.
    pub bbox: Option<Box4>,
    seq: u64,
}

/// Decides when to start on the next picture.
#[derive(Default)]
struct Pace {
    /// Seconds; zero until measured.
    gpu: f32,
    prep: f32,
}

/// Slack for scheduling delays. A late picture leaves the GPU idle, an early one ages.
const MARGIN: f32 = 0.002;

/// Between looks at an empty room. Without it the detector alone would keep the GPU busy.
const EMPTY_PAUSE: Duration = Duration::from_millis(80);

impl Pace {
    fn measured_gpu(&mut self, d: Duration) {
        // One that got stuck must not hold up the next ones for long.
        let d = d.as_secs_f32().min(0.05);
        self.gpu += if self.gpu == 0.0 {
            d
        } else {
            0.1 * (d - self.gpu)
        };
    }

    /// Follows slow pictures quickly and fast ones slowly, to be late only rarely.
    fn measured_prep(&mut self, d: Duration) {
        let d = d.as_secs_f32();
        self.prep += (d - self.prep) * if d > self.prep { 0.3 } else { 0.05 };
    }

    /// `done` is when the GPU finished the last pose, `queued` when the newest of the `ahead`
    /// pictures that it still has to work on was submitted.
    fn start(&self, done: Instant, queued: Instant, ahead: u64) -> Instant {
        let lead = (ahead as f32 * self.gpu - self.prep - MARGIN).max(0.0);
        let began = if ahead > 1 { done } else { done.max(queued) };
        began + Duration::from_secs_f32(lead)
    }
}

/// Overlap of two boxes, 0 to 1.
fn iou(a: Box4, b: Box4) -> f32 {
    let area = |b: Box4| (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let both = area([
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]);
    both / (area(a) + area(b) - both).max(1e-6)
}

/// A prepared picture; without a crop if nobody is in it.
struct Ready {
    slot: Slot,
    crop: Option<Crop>,
    frame: Frame,
    prep: Duration,
    detect: Option<Duration>,
    seq: u64,
}

/// The queue thread: hands pictures to the GPU in order.
fn submit_all(net: &PoseNet, ready: Receiver<Result<Ready>>, jobs: Sender<Result<Job>>) {
    for r in ready {
        let job = r.and_then(|r| {
            Ok(Job {
                work: match r.crop {
                    Some(c) => Work::Pose(net.submit(r.slot, c)?),
                    None => Work::Nobody(r.slot),
                },
                frame: r.frame,
                prep: r.prep,
                detect: r.detect,
                seq: r.seq,
            })
        });
        if jobs.send(job).is_err() {
            return;
        }
    }
}

/// The capture thread's end.
pub struct Feeder {
    det: Detector,
    net: Arc<PoseNet>,
    /// None only while dropping.
    ready_tx: Option<Sender<Result<Ready>>>,
    queue: Option<JoinHandle<()>>,
    replies: Receiver<Reply>,
    /// Slots that were never used.
    spare: Vec<Slot>,
    /// Wait for the right moment; pointless for files, whose pictures do not age.
    live: bool,
    pace: Pace,
    seq: u64,
    /// When the previous picture went to the queue thread, unless it was empty.
    queued: Option<Instant>,
    /// Box of the previous picture, and whether the detector found it.
    last: Option<(Box4, bool)>,
    /// For the next picture. Kept across camera errors.
    ready: Option<(Slot, Option<Box4>)>,
    started: Instant,
}

impl Feeder {
    pub fn new(
        det: Detector,
        net: Arc<PoseNet>,
        slots: Vec<Slot>,
        jobs: Sender<Result<Job>>,
        replies: Receiver<Reply>,
        live: bool,
    ) -> Self {
        let (ready_tx, ready) = channel();
        let queue = {
            let net = net.clone();
            std::thread::spawn(move || submit_all(&net, ready, jobs))
        };
        Self {
            det,
            net,
            ready_tx: Some(ready_tx),
            queue: Some(queue),
            replies,
            spare: slots,
            live,
            pace: Pace::default(),
            seq: 0,
            queued: None,
            last: None,
            ready: None,
            started: Instant::now(),
        }
    }

    /// Returns when it is time to take the next picture, or false if the tracker is gone.
    pub fn wait(&mut self) -> bool {
        if self.ready.is_none() {
            let (slot, bbox) = match self.spare.pop() {
                // The first pictures come before any reply and share the first detection.
                Some(s) => (s, self.last.map(|(b, _)| b)),
                None => {
                    let Ok(r) = self.replies.recv() else {
                        return false;
                    };
                    let bbox = self.next_box(&r);
                    if self.live && self.last.is_none() {
                        std::thread::sleep(EMPTY_PAUSE);
                    }
                    if let Some((done, took)) = r.gpu {
                        self.pace.measured_gpu(took);
                        if let (true, true, Some(q)) = (self.live, self.overlaps(&r), self.queued) {
                            let start = self.pace.start(done, q, self.seq - r.seq - 1);
                            std::thread::sleep(start.saturating_duration_since(Instant::now()));
                        }
                    }
                    let Some(s) = r.slot else { return false };
                    (s, bbox)
                }
            };
            self.ready = Some((slot, bbox));
        }
        self.started = Instant::now();
        true
    }

    /// Whether a newer picture than the answered one is already under way.
    fn overlaps(&self, r: &Reply) -> bool {
        r.seq + 1 < self.seq
    }

    /// Box to crop the next picture with, or None to look for the person again.
    fn next_box(&self, r: &Reply) -> Option<Box4> {
        if !self.overlaps(r) {
            return r.bbox;
        }
        // Each slot follows the person separately. A detection starts both afresh,
        // and if they drift apart, for example onto two people, it is time for a new one.
        match (self.last, r.bbox) {
            (Some((b, true)), _) => Some(b),
            (Some((l, false)), Some(b)) if iou(l, b) < 0.3 => None,
            (_, b) => b,
        }
    }

    /// Prepares a picture and queues it. False if the tracker is gone.
    pub fn push(&mut self, frame: Frame) -> bool {
        let job = self.prepare(frame);
        let ok = job.is_ok();
        let tx = self.ready_tx.as_ref().expect("set until dropped");
        tx.send(job).is_ok() && ok
    }

    fn prepare(&mut self, frame: Frame) -> Result<Ready> {
        let (mut slot, bbox) = self.ready.take().expect("wait() before push()");
        let at = frame.at;
        let mut detect = None;
        let found = match bbox {
            Some(b) => Some((b, false)),
            None => {
                let t = Instant::now();
                let b = self.det.detect(&frame, 0.5)?;
                detect = Some(t.elapsed());
                b.map(|b| (b, true))
            }
        };
        self.last = found;
        let crop = found
            .map(|(b, _)| self.net.crop(&frame, b, &mut slot))
            .transpose()?;
        let end = Instant::now();
        self.queued = crop.map(|_| end);
        // Without the time that the camera took.
        let prep = (end - self.started.max(at)).saturating_sub(detect.unwrap_or_default());
        self.pace.measured_prep(prep);
        self.seq += 1;
        Ok(Ready {
            slot,
            crop,
            frame,
            prep,
            detect,
            seq: self.seq - 1,
        })
    }
}

impl Drop for Feeder {
    fn drop(&mut self) {
        // The engine must be gone before the process tears CUDA down.
        self.ready_tx = None;
        if let Some(q) = self.queue.take() {
            let _ = q.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_just_in_time() {
        let ms = Duration::from_millis;
        let mut p = Pace::default();
        let t = Instant::now();
        assert_eq!(p.start(t, t, 1), t);
        for _ in 0..200 {
            p.measured_gpu(ms(20));
            p.measured_prep(ms(12));
        }
        let wait = |p: &Pace, queued| p.start(t + ms(1), queued, 1) - t;
        let two = p.start(t + ms(1), t + ms(4), 2) - t;
        assert!((two.as_secs_f32() - 0.027).abs() < 1e-4);
        assert!((wait(&p, t).as_secs_f32() - 0.007).abs() < 1e-4);
        // The GPU was idle and only started when the picture came.
        assert!((wait(&p, t + ms(4)).as_secs_f32() - 0.010).abs() < 1e-4);
        // Slower than the GPU: never wait.
        for _ in 0..50 {
            p.measured_prep(ms(40));
        }
        assert_eq!(wait(&p, t), ms(1));
    }

    #[test]
    fn overlap_of_boxes() {
        let b = [0.0, 0.0, 10.0, 10.0];
        assert_eq!(iou(b, b), 1.0);
        assert!((iou(b, [5.0, 0.0, 15.0, 10.0]) - 1.0 / 3.0).abs() < 1e-6);
        assert_eq!(iou(b, [20.0, 0.0, 30.0, 10.0]), 0.0);
        assert_eq!(iou([0.0; 4], [0.0; 4]), 0.0);
    }
}
