/// Also tells the recording, if there is one.
macro_rules! eprintln {
    ($($t:tt)*) => {
        crate::record::say(format!($($t)*))
    };
}

mod calib;
mod capture;
mod detect;
mod filter;
mod head;
mod hwjpeg;
mod image;
mod jpeg;
mod legs;
mod osc;
mod pictures;
mod pipeline;
mod pose;
mod record;
mod replay;
mod session;
mod shape;
mod smooth;
mod solve;
mod stand;
mod steamvr;
mod supervise;
#[cfg(test)]
mod testrun;
mod tracking;
mod trt;
mod web;

use anyhow::{Context, Result};
use capture::is_live;
use clap::{Parser, ValueEnum};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, clap::ValueEnum)]
enum Jpeg {
    Circuit,
    Cpu,
}

#[derive(Clone, Copy, PartialEq, clap::ValueEnum)]
enum Unit {
    Gpu,
    Dla,
}

#[derive(clap::Subcommand)]
enum Command {
    /// Run a recording through the solver of this program, without camera, network or SteamVR
    Replay(replay::Args),
}

/// Single-camera full-body tracking for SteamVR on TensorRT.
#[derive(Parser)]
#[command(args_conflicts_with_subcommands = true)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
    /// Video file, /dev/videoN, csi:N, or gst:<pipeline ending in system-memory video>
    #[arg(short, long, default_value = "/dev/video0")]
    input: String,
    #[arg(long, default_value = "/mnt/nas/bench/engines/rtmdet_raw_fp16.engine")]
    det: PathBuf,
    /// Where the pose network runs. gpu: RTMW3D, with depth and hands. dla: RTMPose body26 on an
    /// NVDLA core, faster, but without depth, which matters only while no headset is tracked
    #[arg(long, value_enum, default_value = "gpu")]
    pose: Unit,
    /// Engine for --pose gpu
    #[arg(long, default_value = "/mnt/nas/fbt/models/rtmw3d-l_fp16.engine")]
    pose_gpu: PathBuf,
    /// Engine for --pose dla, with the weights of its head next to it as .head
    #[arg(long, default_value = "/mnt/nas/fbt/models/m26_256_dla_fp16.engine")]
    pose_dla: PathBuf,
    /// NVDLA core for --pose dla
    #[arg(long, default_value_t = 0)]
    dla_core: u8,
    /// What decodes the camera's JPEG pictures. circuit: the Jetson's own circuit and the GPU,
    /// which spares the CPU. The CPU takes over if that fails
    #[arg(long, value_enum, default_value = "circuit")]
    jpeg: Jpeg,
    /// Camera mode
    #[arg(long, default_value_t = 1280)]
    width: u32,
    #[arg(long, default_value_t = 720)]
    height: u32,
    /// Frame rate; the camera's default if omitted
    #[arg(long)]
    fps: Option<u32>,
    /// Play a video file in real time, forever
    #[arg(long)]
    demo: bool,
    /// Web preview address; empty to disable
    #[arg(long, default_value = "0.0.0.0:8080")]
    web: String,
    /// Accept web and driver connections from any network, not just the USB cable.
    /// This exposes the camera image to everyone who can reach this machine.
    #[arg(long)]
    lan: bool,
    /// Body size and camera placement, edited from the web page
    #[arg(long, default_value = "fbt.conf")]
    config: PathBuf,
    #[arg(long, default_value = "/mnt/nas/fbt/dist/fbt-driver.zip")]
    driver_zip: PathBuf,
    #[arg(long, default_value = "/mnt/nas/fbt/tools/calibrate.py")]
    calibrator: PathBuf,
    /// Poses per second sent to SteamVR, filled in between camera frames. Twice the usual
    /// 90 Hz display rate, so that each displayed frame finds a fresh pose.
    #[arg(long, default_value_t = 180.0)]
    rate: f32,
    /// Also send VRChat OSC trackers to this address, e.g. 192.168.1.50:9000
    #[arg(long)]
    osc: Option<String>,
    #[command(flatten)]
    tuning: tracking::Tuning,
    /// Record everything that decides what the trackers do, for `fbt replay`, to a new folder in
    /// recordings/ next to the settings. It is named after the time, and the memo if there is one
    #[arg(long, value_name = "MEMO", value_parser = session::memo)]
    record: Option<Option<String>>,
    /// With --record: also keep the pictures with a person in them, as
    /// /dev/shm/fbt/<name of the recording>/<frame>.jpg. Only for cameras that send JPEG
    #[arg(long, requires = "record")]
    pictures: bool,
    /// Megabytes that all pictures in /dev/shm/fbt together may take
    #[arg(long, default_value_t = 1000)]
    pictures_mb: usize,
    /// Pictures under way at once: 2 keeps the network busy, 1 crops with the previous pose, 3
    /// helps if preparing a picture takes longer than the network
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u8).range(1..=3))]
    slots: u8,
    /// Run without the process that watches this one and starts it again when it fails
    #[arg(long)]
    alone: bool,
    /// Stop after this many frames and print timings
    #[arg(long)]
    frames: Option<usize>,
}

/// Feeds frames until the end of the file; cameras are reopened after errors.
///
/// The feeder says when to take a frame, so the tracker always gets the newest one instead of
/// one that aged while the previous inference ran.
fn grab(a: &Args, mut feed: pipeline::Feeder, web: &web::Shared) -> Result<()> {
    let live = is_live(&a.input);
    loop {
        let r = capture::Capture::open(&a.input, a.width, a.height, a.fps, a.demo).and_then(
            |mut cap| {
                cap.keep_jpeg = a.pictures;
                cap.circuit = (a.jpeg == Jpeg::Circuit).then(capture::Circuit::new);
                loop {
                    if !feed.wait() {
                        return Ok(false);
                    }
                    let Some(f) = cap.next()? else { break };
                    if !feed.push(f) {
                        return Ok(false);
                    }
                }
                Ok(true)
            },
        );
        match r {
            Ok(false) => return Ok(()),
            Ok(true) if a.demo => continue,
            Ok(true) if !live => return Ok(()),
            Err(e) if !live => return Err(e),
            r => {
                let msg = r
                    .err()
                    .map_or("camera stream ended".into(), |e| format!("{e:#}"));
                eprintln!("camera unavailable, retrying: {msg}");
                web.publish(None, "{\"error\":\"camera\"}".into());
                for _ in 0..30 {
                    if supervise::stopping() {
                        return Ok(());
                    }
                    // Waiting for the camera is not hanging.
                    supervise::alive();
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }
    }
}

fn state_json(
    frame: (usize, usize),
    fps: f32,
    ms: f32,
    age: f32,
    link: &steamvr::Link,
    tracking: &tracking::Tracking,
    k: &[pose::Keypoint],
    joints: &[Option<solve::V3>],
) -> String {
    let mut o = String::with_capacity(6000);
    let calib = &tracking.calib;
    let al = calib.current;
    let _ = write!(
        o,
        "{{\"w\":{},\"h\":{},\"fps\":{fps:.1},\"ms\":{ms:.1},\"driver\":{},\"driver_version\":\"{}\",\"hmd\":{},\"aligned\":{},\"progress\":{:.2},\"residual_mm\":{:.0},\"lag_ms\":{},\"hmd_gap_ms\":{},\"eyes\":{},\"k\":[",
        frame.0, frame.1, link.connected(), link.driver_version(), tracking.hmd_tracked(Instant::now()), al.is_some() && !calib.collecting(), calib.progress(),
        al.map_or(0.0, |a| a.sigma * 1e3), al.map_or(0, |a| a.lag.as_millis()),
        link.hmd_gap().as_millis(), tracking::eyes_seen(k, frame),
    );
    for (i, p) in k.iter().enumerate() {
        let _ = write!(
            o,
            "{}[{:.1},{:.1},{:.2}]",
            if i > 0 { "," } else { "" },
            p.u,
            p.v,
            p.score
        );
    }
    o.push_str("],\"p\":[");
    for (i, p) in joints.iter().enumerate() {
        o.push_str(if i > 0 { "," } else { "" });
        match p {
            Some(p) => {
                let _ = write!(o, "[{:.3},{:.3},{:.3}]", p[0], p[1], p[2]);
            }
            None => o.push_str("null"),
        }
    }
    let _ = write!(o, "],\"age_ms\":{age:.1}}}");
    o
}

fn report(name: &str, v: &mut [f32]) {
    if v.is_empty() {
        return;
    }
    v.sort_by(f32::total_cmp);
    let mean = v.iter().sum::<f32>() / v.len() as f32;
    let at = |q: usize| v[(v.len() * q / 100).min(v.len() - 1)];
    eprintln!(
        "  {name:<7} n={:<5} mean {mean:5.1} ms  p50 {:5.1}  p99 {:5.1}",
        v.len(),
        at(50),
        at(99)
    );
}

/// The threads that prepare pictures. Dropping this ends them, also after an error or a panic, so
/// that no inference is under way when the process ends.
struct Workers {
    reply: Option<Sender<pipeline::Reply>>,
    jobs: Option<Receiver<Result<pipeline::Job>>>,
    grabber: Option<std::thread::JoinHandle<Result<()>>>,
}

impl Workers {
    /// The next picture, or None at the end.
    fn next(&self) -> Option<Result<pipeline::Job>> {
        let jobs = self.jobs.as_ref()?;
        while !supervise::stopping() {
            match jobs.recv_timeout(Duration::from_millis(100)) {
                Ok(j) => return Some(j),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        None
    }

    fn answer(&self, r: pipeline::Reply) {
        // Fails only if the other end is gone already.
        let _ = self.reply.as_ref().map(|t| t.send(r));
    }

    fn finish(&mut self) -> Result<()> {
        self.reply = None;
        self.jobs = None;
        self.grabber.take().map_or(Ok(()), |g| {
            g.join()
                .map_err(|_| anyhow::anyhow!("capture thread panicked"))?
        })
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        if let Err(e) = self.finish() {
            eprintln!("capture: {e:#}");
        }
    }
}

fn main() -> Result<()> {
    let mut a = Args::parse();
    if let Some(Command::Replay(r)) = a.command.take() {
        return replay::run(&r);
    }
    supervise::stop_on_signals();
    let first = !supervise::supervised();
    let place = Path::new(pictures::PLACE);
    match pictures::left(place).filter(|_| first) {
        Some(l) if a.pictures => anyhow::bail!("{l}"),
        Some(l) => eprintln!("{l}"),
        None => {}
    }
    // There were none at the start, so whatever is there at the end is from this run.
    let tell = first && a.pictures;
    let kept = || {
        if let Some(l) = pictures::left(place).filter(|_| tell) {
            eprintln!("{l}");
        }
    };
    if first && watched(&a) {
        let name = || a.record.as_ref().map(new_name);
        let r = supervise::run(name, |n| recordings(&a).join(n).is_dir());
        kept();
        return r;
    }
    let disk = record::Disk::start();
    // Also after a panic, the last frames before it must reach the disk.
    let run = std::panic::AssertUnwindSafe(|| track(Arc::new(a), &disk));
    let r = std::panic::catch_unwind(run);
    disk.finish(&match &r {
        Ok(Ok(why)) => why.to_string(),
        Ok(Err(e)) => format!("error: {e:#}"),
        Err(_) => "panic".into(),
    });
    kept();
    match r {
        Ok(r) => r.map(drop),
        Err(p) => std::panic::resume_unwind(p),
    }
}

fn recordings(a: &Args) -> PathBuf {
    a.config.with_file_name("recordings")
}

fn new_name(memo: &Option<String>) -> String {
    session::name(memo.as_deref().unwrap_or_default())
}

/// Whether this process only watches another one that does the work.
fn watched(a: &Args) -> bool {
    is_live(&a.input) && a.frames.is_none() && !a.alone
}

/// The proportions of the user's body, if somebody measured them.
fn shape(a: &Args) -> Result<shape::Shape> {
    let p = a.config.with_file_name("body.conf");
    let text = match std::fs::read_to_string(&p) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        r => r.with_context(|| format!("{}", p.display()))?,
    };
    shape::Shape::parse(&text).map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))
}

fn settings(a: &Args) -> web::Settings {
    let mut s = web::Settings::default();
    if let Ok(t) = std::fs::read_to_string(&a.config) {
        s.apply(&t);
    }
    s
}

/// What a recording should know about where it comes from.
fn about(a: &Args, memo: &str, previous: Option<String>, reason: Option<String>) -> About {
    let net = match a.pose {
        Unit::Gpu => &a.pose_gpu,
        Unit::Dla => &a.pose_dla,
    };
    let mut out = vec![
        ("memo", memo.to_string()),
        ("previous", previous.unwrap_or_default()),
        ("restart_reason", reason.unwrap_or_default()),
    ];
    out.extend(session::PROGRAM.map(|(k, v)| (k, v.to_string())));
    for (keys, p) in [
        (["network", "network_bytes", "network_date"], net),
        (["detector", "detector_bytes", "detector_date"], &a.det),
    ] {
        let file = std::fs::metadata(p).ok();
        let date = file.as_ref().and_then(|m| m.modified().ok());
        let values = [
            p.file_name().unwrap_or_default().to_string_lossy().into(),
            file.map_or(String::new(), |m| m.len().to_string()),
            date.map_or(String::new(), session::date),
        ];
        out.extend(keys.into_iter().zip(values));
    }
    let fps = a.fps.map_or(String::new(), |f| format!("@{f}"));
    out.push(("input", a.input.clone()));
    out.push(("mode", format!("{}x{}{fps}", a.width, a.height)));
    // How long a picture takes depends on these.
    out.push(("slots", a.slots.to_string()));
    let jpeg = a.jpeg.to_possible_value();
    out.push(("jpeg", jpeg.map_or(String::new(), |v| v.get_name().into())));
    out.push(("rate", a.rate.to_string()));
    out
}

type About = Vec<(&'static str, String)>;

/// Tracks until the input ends or somebody stops it; returns why.
fn track(a: Arc<Args>, disk: &record::Disk) -> Result<&'static str> {
    let started = Instant::now();
    trt::separate_queues();
    if a.record.is_some() {
        record::listen(disk);
    }
    let shared = Arc::new(web::Shared::new(
        settings(&a),
        a.config.clone(),
        a.driver_zip.clone(),
        a.calibrator.clone(),
        a.lan,
        disk.clone(),
    ));
    let mut link = steamvr::Link::new(a.lan, a.rate).context("driver socket")?;
    let placement = a.config.with_file_name("camera.conf");
    let mut placed = std::fs::read_to_string(&placement).unwrap_or_default();
    let mut placed_at = Instant::now();
    let setup = tracking::Setup {
        tuning: a.tuning,
        shape: shape(&a)?,
        camera: calib::CamPose::parse(&placed),
    };
    let mut tracking = tracking::Tracking::new(setup);
    let (mut recorder, mut pictures) = (None, None);
    if let Some(memo) = &a.record {
        let [name, previous, reason] = supervise::recording();
        let name = name.unwrap_or_else(|| new_name(memo));
        let dir = recordings(&a).join(&name);
        let about = about(&a, memo.as_deref().unwrap_or_default(), previous, reason);
        let start = session::Start {
            setup,
            settings: *shared.settings.lock().unwrap(),
            lens: *shared.lens.lock().unwrap(),
        };
        let depth = a.pose == Unit::Gpu;
        recorder = Some(record::Recorder::new(
            disk.clone(),
            dir,
            about,
            start,
            depth,
            started,
        ));
        if a.pictures {
            let (place, max) = (Path::new(pictures::PLACE), a.pictures_mb * 1_000_000);
            pictures = Some(pictures::Pictures::new(place, &name, max));
        }
    }
    let osc = a
        .osc
        .as_deref()
        .map(osc::Sender::new)
        .transpose()
        .context("OSC socket")?;
    if !a.web.is_empty() {
        web::spawn(&a.web, shared.clone())?;
        eprintln!(
            "preview: http://{} (http://192.168.55.1:{} over USB)",
            a.web,
            a.web.rsplit(':').next().unwrap_or("")
        );
    }
    let det = detect::Detector::load(&a.det)?;
    let (net, slots) = match a.pose {
        Unit::Gpu => pose::PoseNet::load(&a.pose_gpu, a.slots.into())?,
        Unit::Dla => pose::PoseNet::load_dla(&a.pose_dla, a.dla_core, a.slots.into())?,
    };
    let net = Arc::new(net);
    supervise::must_finish();

    // Decoding, cropping and queueing run on their own thread to overlap inference.
    let (tx, jobs) = channel();
    let (reply, replies) = channel();
    let feed = pipeline::Feeder::new(det, net.clone(), slots, tx, replies, is_live(&a.input));
    let grabber = {
        let (a, shared) = (a.clone(), shared.clone());
        std::thread::spawn(move || grab(&a, feed, &shared))
    };
    let mut workers = Workers {
        reply: Some(reply),
        jobs: Some(jobs),
        grabber: Some(grabber),
    };

    let (mut t_det, mut t_pose, mut t_decode, mut t_post) = (vec![], vec![], vec![], vec![]);
    let (mut t_prep, mut t_queue, mut t_idle, mut t_age) = (vec![], vec![], vec![], vec![]);
    let mut gpu_free: Option<Instant> = None;
    let (mut n, mut lost, mut fps) = (0usize, 0usize, 0.0f32);
    let mut start = Instant::now();
    let mut last = Instant::now();
    let ms = |t: Instant| t.elapsed().as_secs_f32() * 1e3;
    let log = |v: &mut Vec<f32>, x: f32| {
        if v.len() < 100_000 {
            v.push(x)
        }
    };

    while a.frames.map_or(true, |max| n < max) {
        let Some(job) = workers.next() else { break };
        let job = job?;
        // Submitted, not finished: a hang in the first inference counts as one from here on.
        supervise::alive();
        let mut answer = job.reply();
        let frame = job.frame;
        if n == 0 {
            start = Instant::now();
        }
        n += 1;
        let arrived = frame.at;
        let packets = link.poll();

        log(&mut t_prep, job.prep.as_secs_f32() * 1e3);
        if let Some(d) = job.detect {
            log(&mut t_det, d.as_secs_f32() * 1e3);
        }
        let mut k = vec![];
        let (mut given, mut ready) = (None, Instant::now());
        match job.work {
            pipeline::Work::Nobody(slot) => {
                gpu_free = None;
                answer.slot = Some(slot);
            }
            pipeline::Work::Pose(p) => {
                let submitted = p.submitted;
                given = Some((p.crop, submitted));
                log(&mut t_queue, p.queueing.as_secs_f32() * 1e3);
                let (slot, done, kpts) = net.finish(p)?;
                log(&mut t_decode, ms(done));
                // It waited in the queue while the GPU was busy with the previous one.
                let began = gpu_free.map_or(submitted, |f| f.max(submitted));
                if let Some(f) = gpu_free {
                    log(&mut t_idle, (began - f).as_secs_f32() * 1e3);
                }
                log(&mut t_pose, (done - began).as_secs_f32() * 1e3);
                gpu_free = Some(done);
                answer.slot = Some(slot);
                answer.gpu = Some((done, done - began));
                (k, ready) = (kpts, done);
            }
        }
        supervise::worked();
        let s = *shared.settings.lock().unwrap();
        let input = tracking::Input {
            at: arrived,
            camera_t: frame.t,
            ready,
            size: (frame.w, frame.h),
            keypoints: &k,
            packets: &packets,
            realign: shared.realign.swap(false, Relaxed),
            settings: s,
            lens: *shared.lens.lock().unwrap(),
        };
        let t = Instant::now();
        let out = tracking.step(&input);
        if !k.is_empty() {
            log(&mut t_post, ms(t));
        }
        if out.joints.is_empty() {
            lost += 1;
        }
        // Lets the capture thread start on the next picture.
        answer.bbox = out.bbox;
        workers.answer(answer);
        let sent = Instant::now();
        if out.place.is_some() {
            link.send(sent, &out.trackers.poses);
        }
        if let Some(r) = &mut recorder {
            r.frame(&input, given, &out, sent);
        }
        if let (Some(p), Some(j), false) = (&mut pictures, &frame.jpeg, k.is_empty()) {
            if disk.recording() {
                p.keep(n - 1, j);
            }
        }
        if placed_at.elapsed() > Duration::from_secs(10) {
            placed_at = Instant::now();
            if let Some(c) = tracking.calib.proven().map(|c| c.to_text()) {
                if c != placed {
                    disk.save(&placement, c.clone());
                    placed = c;
                }
            }
        }
        if let Some(c) = tracking.calib.current {
            shared.store_camera(c.height(s.user_height), c.pitch());
        }
        let room = tracking::to_preview(out.place, &s);
        let joints: Vec<_> = out.joints.iter().map(|p| p.map(&room)).collect();
        if let (Some(o), false) = (&osc, joints.is_empty()) {
            let facing = out.facing.map(|v| tracking::turned(v, &room));
            o.send(&tracking::trackers(&joints, facing, &s));
        }
        let age = ms(arrived);
        log(&mut t_age, age);
        let period = last.elapsed().as_secs_f32().max(1e-3);
        last = Instant::now();
        fps += 0.05 * (1.0 / period - fps);
        let state = state_json(
            (frame.w, frame.h),
            fps,
            t_pose.last().copied().unwrap_or(0.0),
            age,
            &link,
            &tracking,
            &k,
            &joints,
        );
        shared.publish(Some(frame), state);
    }
    let secs = start.elapsed().as_secs_f32();
    workers.finish()?;
    eprintln!(
        "{n} frames in {secs:.1} s = {:.1} fps, {lost} without a pose",
        n as f32 / secs
    );
    report("detect", &mut t_det);
    report("prep", &mut t_prep);
    report("queue", &mut t_queue);
    report("pose", &mut t_pose);
    report("idle", &mut t_idle);
    report("decode", &mut t_decode);
    report("post", &mut t_post);
    report("age", &mut t_age);
    Ok(if supervise::stopping() {
        "asked to stop"
    } else if a.frames.is_some_and(|max| n >= max) {
        "enough frames"
    } else {
        "end of the input"
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_cameras_are_watched() {
        let w = |a: &[&str]| watched(&Args::parse_from([&["fbt"], a].concat()));
        assert!(w(&[]) && w(&["-i", "/dev/video1", "--lan"]) && w(&["-i", "csi:0"]));
        assert!(!w(&["--alone"]) && !w(&["--frames", "9"]));
        assert!(!w(&["-i", "a.mp4"]) && !w(&["-i", "/dev/shm/a.mp4"]));
    }
}
