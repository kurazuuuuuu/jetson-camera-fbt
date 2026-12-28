/// Messages are not worth failing for: the usual one panics when the terminal is gone.
macro_rules! eprintln {
    ($($t:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), $($t)*);
    }};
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
mod pipeline;
mod pose;
mod shape;
mod smooth;
mod solve;
mod stand;
mod steamvr;
mod supervise;
mod trt;
mod web;

use anyhow::{Context, Result};
use capture::is_live;
use clap::Parser;
use std::fmt::Write as _;
use std::path::PathBuf;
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

/// Single-camera full-body tracking for SteamVR on TensorRT.
#[derive(Parser)]
struct Args {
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
    /// Keypoint confidence threshold
    #[arg(long, default_value_t = 0.35)]
    thr: f32,
    /// Smoothing: lower is steadier but laggier
    #[arg(long, default_value_t = 3.0)]
    min_cutoff: f32,
    /// Smoothing: higher follows fast motion more closely
    #[arg(long, default_value_t = 1.5)]
    beta: f32,
    /// Smoothing of depth, which is several times noisier than the image position
    #[arg(long, default_value_t = 0.7)]
    depth_cutoff: f32,
    #[arg(long, default_value_t = 0.3)]
    depth_beta: f32,
    /// Record keypoints and HMD positions with their arrival times, for offline analysis
    #[arg(long)]
    record: Option<PathBuf>,
    /// With --record: also keep the pictures with a person in them in this new directory, named
    /// by the camera time in the recording
    #[arg(long, requires = "record")]
    pictures: Option<PathBuf>,
    /// Stop keeping pictures after this many megabytes
    #[arg(long, default_value_t = 1000)]
    pictures_mb: usize,
    /// Write per-frame joints as CSV
    #[arg(long)]
    csv: Option<PathBuf>,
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

const BODY: usize = 23;

/// Feeds frames until the end of the file; cameras are reopened after errors.
///
/// The feeder says when to take a frame, so the tracker always gets the newest one instead of
/// one that aged while the previous inference ran.
fn grab(a: &Args, mut feed: pipeline::Feeder, web: &web::Shared) -> Result<()> {
    let live = is_live(&a.input);
    loop {
        let r = capture::Capture::open(&a.input, a.width, a.height, a.fps, a.demo).and_then(
            |mut cap| {
                cap.keep_jpeg = a.pictures.is_some();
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

/// Per-person tracking state, cleared whenever the person is lost.
struct Body {
    bbox: Option<detect::Box4>,
    root: Option<f32>,
    /// Takes over once the HMD's place is known; the rest is for use without an HMD.
    legs: legs::Solver,
    /// Last known place of the HMD and its age, to bridge short gaps.
    anchor: Option<(legs::Anchor, f32)>,
    dist: filter::OneEuro,
    /// Camera space x, y, z.
    joints: Vec<[filter::OneEuro; 3]>,
    gates: [filter::Gate; BODY],
    /// Joints in use; they are dropped at a lower confidence than they are picked up.
    on: [bool; BODY],
}

impl Body {
    fn new(a: &Args, shape: shape::Shape) -> Self {
        Self {
            bbox: None,
            root: None,
            legs: legs::Solver::new(shape),
            anchor: None,
            dist: filter::OneEuro::new(0.5, 0.1),
            joints: {
                let side = filter::OneEuro::new(a.min_cutoff, a.beta);
                let depth = filter::OneEuro::new(a.depth_cutoff, a.depth_beta);
                vec![[side, side, depth]; BODY]
            },
            gates: [filter::Gate::default(); BODY],
            on: [false; BODY],
        }
    }

    /// Where hips, chest and feet point, in the space `f` maps camera space to.
    fn facing(&self, f: impl Fn(solve::V3) -> solve::V3) -> Option<[solve::V3; 4]> {
        let o = f([0.0; 3]);
        self.anchor?;
        Some(self.legs.facing().map(|v| solve::sub(f(v), o)))
    }

    /// Camera-space joints, or None if the pose is unusable. Corrects the depths in `k`.
    fn solve(
        &mut self,
        k: &mut [pose::Keypoint],
        cam: &solve::Camera,
        height: f32,
        anchor: Option<legs::Anchor>,
        thr: f32,
        dt: f32,
    ) -> Option<Vec<Option<solve::V3>>> {
        // Without hips there is no root to hang the body on, only guesses.
        if k[11].score.max(k[12].score) <= thr {
            return None;
        }
        self.anchor = match (anchor, self.anchor) {
            (Some(a), _) => Some((a, 0.0)),
            (None, Some((a, age))) if age < 0.5 => Some((a, age + dt)),
            _ => None,
        };
        if let Some((a, _)) = &self.anchor {
            let rays = std::array::from_fn(|i| {
                let [x, y] = cam.ray(&k[i]);
                [x, y, k[i].score]
            });
            return Some(self.legs.step(&rays, a, height, cam.f, dt).to_vec());
        }
        // Fastest credible joint motion (m/s) and normal detector noise (m), as pixels.
        let px = cam.f / self.root.unwrap_or(2.5);
        for (g, k) in self.gates.iter_mut().zip(k.iter_mut()) {
            [k.u, k.v, k.z] = g.update([k.u, k.v, k.z], dt, 8.0 * px, 0.04 * px);
        }
        let start = solve::root_distance(k, cam, height, thr)?;
        let root = solve::fit_depth(k, cam, height, thr, start, self.root);
        self.root = Some(root);
        let root = self.dist.update(root, dt, 1.0);
        Some(
            self.joints
                .iter_mut()
                .zip(self.on.iter_mut())
                .zip(k.iter())
                .map(|((f, on), k)| {
                    *on = k.score > if *on { thr * 0.7 } else { thr };
                    if !*on {
                        f.iter_mut().for_each(|f| f.reset());
                        return None;
                    }
                    let trust = ((k.score - 0.3) / 0.4).clamp(0.3, 1.0);
                    // Smooth depth first: it scales the sideways position too.
                    let z = f[2].update(root + k.z, dt, trust);
                    let p = cam.lift(k, z - k.z);
                    let p = [
                        f[0].update(p[0], dt, trust),
                        f[1].update(p[1], dt, trust),
                        p[2],
                    ];
                    Some(p)
                })
                .collect(),
        )
    }
}

/// Whether the eyes are inside the `w` x `h` picture. Outside of it the network guesses their
/// place, with high confidence.
fn eyes_seen(k: &[pose::Keypoint], (w, h): (usize, usize)) -> bool {
    let m = 0.03 * h as f32;
    k.len() > 2
        && k[1..3].iter().all(|k| {
            k.score > 0.5 && k.u > m && k.v > m && k.u < w as f32 - m && k.v < h as f32 - m
        })
}

/// Direction of the middle of the eyes. A headset hides them, but the network still places
/// them well. `seen` holds the original pixels, `ideal` the undistorted ones.
fn eyes(
    seen: &[pose::Keypoint],
    ideal: &[pose::Keypoint],
    cam: &solve::Camera,
    size: (usize, usize),
) -> Option<[f32; 2]> {
    let (l, r) = (cam.ray(&ideal[1]), cam.ray(&ideal[2]));
    eyes_seen(seen, size).then_some([(l[0] + r[0]) / 2.0, (l[1] + r[1]) / 2.0])
}

/// What the HMD tells about a frame that arrived at `at`.
fn anchor(
    calib: &calib::Calib,
    place: Option<calib::CamPose>,
    at: Instant,
    stature: f32,
) -> Option<legs::Anchor> {
    let (c, hmd) = (place?, calib.head(at)?);
    (hmd[2] > 0.3).then(|| legs::Anchor {
        hmd,
        face: calib.facing(at),
        hands: calib.hands(at),
        up: c.up(),
        height: c.height(stature),
    })
}

fn state_json(
    frame: (usize, usize),
    fps: f32,
    ms: f32,
    age: f32,
    link: &steamvr::Link,
    k: &[pose::Keypoint],
    joints: &[Option<solve::V3>],
) -> String {
    let mut o = String::with_capacity(6000);
    let al = link.calib.current;
    let _ = write!(
        o,
        "{{\"w\":{},\"h\":{},\"fps\":{fps:.1},\"ms\":{ms:.1},\"driver\":{},\"driver_version\":\"{}\",\"hmd\":{},\"aligned\":{},\"progress\":{:.2},\"residual_mm\":{:.0},\"lag_ms\":{},\"hmd_gap_ms\":{},\"eyes\":{},\"k\":[",
        frame.0, frame.1, link.connected(), link.driver_version(), link.hmd_tracked(), al.is_some() && !link.calib.collecting(), link.calib.progress(),
        al.map_or(0.0, |a| a.sigma * 1e3), al.map_or(0, |a| a.lag.as_millis()),
        link.hmd_gap().as_millis(), eyes_seen(k, frame),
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
    let a = Arc::new(Args::parse());
    supervise::stop_on_signals();
    if !supervise::supervised() {
        if let Some(p) = a.pictures.as_ref().filter(|p| p.exists()) {
            anyhow::bail!("{} exists already", p.display());
        }
        if watched(&a) {
            return supervise::run();
        }
    }
    track(a)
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
    let mut s = web::Settings {
        user_height: 1.7,
        hfov: 70.0,
        cam_height: 1.0,
        cam_pitch: 0.0,
        elbows: 0.0,
    };
    if let Ok(t) = std::fs::read_to_string(&a.config) {
        s.apply(&t);
    }
    s
}

fn track(a: Arc<Args>) -> Result<()> {
    trt::separate_queues();
    let shape = shape(&a)?;
    let shared = Arc::new(web::Shared::new(
        settings(&a),
        a.config.clone(),
        a.driver_zip.clone(),
        a.calibrator.clone(),
        a.lan,
    ));
    let mut link = steamvr::Link::new(a.lan, a.rate).context("driver socket")?;
    if let Some(p) = &a.record {
        link.record(&supervise::output(p))?;
    }
    // Where the camera stood last time. It is checked against the HMD before it is relied on.
    let placement = a.config.with_file_name("camera.conf");
    let mut placed = std::fs::read_to_string(&placement).unwrap_or_default();
    let mut placed_at = Instant::now();
    link.calib.restore(calib::CamPose::parse(&placed));
    let pictures = a.pictures.as_deref().map(supervise::output);
    if let Some(p) = &pictures {
        std::fs::create_dir(p).with_context(|| format!("{}", p.display()))?;
    }
    let mut room = a.pictures_mb * 1_000_000;
    let osc = a
        .osc
        .as_deref()
        .map(osc::Sender::new)
        .transpose()
        .context("OSC socket")?;
    let mut csv = a
        .csv
        .as_deref()
        .map(|p| std::fs::File::create(supervise::output(p)))
        .transpose()?
        .map(std::io::BufWriter::new);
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

    let mut body = Body::new(&a, shape);
    let mut stand = stand::Stand::new(shape);
    let (mut t_det, mut t_pose, mut t_decode, mut t_post) = (vec![], vec![], vec![], vec![]);
    let (mut t_prep, mut t_queue, mut t_idle, mut t_age) = (vec![], vec![], vec![], vec![]);
    let mut gpu_free: Option<Instant> = None;
    let (mut n, mut lost, mut last_t, mut fps) = (0usize, 0usize, 0.0f64, 0.0f32);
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
        let dt = (frame.t - last_t) as f32;
        last_t = frame.t;
        let arrived = frame.at;
        link.poll();
        if shared.realign.swap(false, Relaxed) {
            link.calib.recollect();
        }

        log(&mut t_prep, job.prep.as_secs_f32() * 1e3);
        if let Some(d) = job.detect {
            log(&mut t_det, d.as_secs_f32() * 1e3);
        }
        let mut k = vec![];
        let mut joints = None;
        let place = link.calib.step(dt.clamp(0.0, 0.2));
        if placed_at.elapsed() > Duration::from_secs(10) {
            placed_at = Instant::now();
            if let Some(c) = link.calib.proven().map(|c| c.to_text()) {
                if c != placed {
                    if let Err(e) = std::fs::write(&placement, &c) {
                        eprintln!("saving {}: {e}", placement.display());
                    }
                    placed = c;
                }
            }
        }
        let s = *shared.settings.lock().unwrap();
        match job.work {
            pipeline::Work::Nobody(slot) => {
                body.bbox = None;
                gpu_free = None;
                answer.slot = Some(slot);
            }
            pipeline::Work::Pose(p) => {
                let submitted = p.submitted;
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
                k = kpts;
            }
        }
        supervise::worked();
        if !k.is_empty() {
            link.record_frame(arrived, last_t, &k);
            if let (Some(dir), Some(j)) = (&pictures, &frame.jpeg) {
                if room >= j.len() {
                    room -= j.len();
                    if let Err(e) = std::fs::write(dir.join(format!("{last_t:.4}.jpg")), j) {
                        eprintln!("keeping pictures stopped: {e}");
                        room = 0;
                    }
                } else if room > 0 {
                    eprintln!("keeping pictures stopped: limit reached");
                    room = 0;
                }
            }
            let t = Instant::now();
            body.bbox = pose::body_box(&k, a.thr);
            let lens = shared
                .lens
                .lock()
                .unwrap()
                .filter(|l| l.fits(frame.w, frame.h));
            let cam = match &lens {
                Some(l) => solve::Camera::from_lens(frame.w, frame.h, l),
                None => solve::Camera::from_hfov(frame.w, frame.h, s.hfov),
            };
            // The overlay needs the original pixels, the solver the undistorted ones.
            let mut ideal = k.clone();
            if let Some(l) = &lens {
                cam.rectify(&mut ideal, l, frame.w);
            }
            if link.hmd_tracked() {
                if let Some(ray) = eyes(&k, &ideal, &cam, (frame.w, frame.h)) {
                    link.calib.push_head(arrived, ray);
                }
            }
            let anchor = anchor(&link.calib, place, arrived, s.user_height);
            joints = body
                .bbox
                .and_then(|_| body.solve(&mut ideal, &cam, s.user_height, anchor, a.thr, dt));
            log(&mut t_post, ms(t));
        }
        if joints.is_none() {
            lost += 1;
            body = Body::new(&a, shape);
        }
        // Lets the capture thread start on the next picture.
        answer.bbox = body.bbox;
        workers.answer(answer);
        let in_cam = joints.unwrap_or_default();
        if let Some(c) = place {
            let f = c.to_world();
            let mut world: Vec<_> = in_cam.iter().map(|p| p.map(&f)).collect();
            let mut facing = (!world.is_empty()).then(|| body.facing(&f)).flatten();
            let floor = f([0.0; 3])[1] - c.height(s.user_height);
            let seen = link.calib.devices(arrived, floor);
            stand.step(seen, s.user_height, dt, &mut world, &mut facing);
            if world.is_empty() {
                world.resize(23, None);
            }
            let mut out = osc::trackers(&world, facing);
            out.retain(|t| s.elbows > 0.5 || !matches!(t.id, "7" | "8"));
            link.send(&out);
        }
        // The preview stands on the floor in front of the camera, with or without an HMD.
        let (high, pitch) = place.map_or((s.cam_height, s.cam_pitch), |c| {
            (c.height(s.user_height), c.pitch())
        });
        if let Some(c) = link.calib.current {
            shared.store_camera(c.height(s.user_height), c.pitch());
        }
        let joints: Vec<_> = in_cam
            .iter()
            .map(|p| p.map(|p| solve::to_room(p, high, pitch.to_radians())))
            .collect();
        let elbows = s.elbows > 0.5;
        if let (Some(s), false) = (&osc, joints.is_empty()) {
            let room = |p| solve::to_room(p, high, pitch.to_radians());
            let mut out = osc::trackers(&joints, body.facing(room));
            out.retain(|t| elbows || !matches!(t.id, "7" | "8"));
            s.send(&out);
        }
        if let Some(o) = &mut csv {
            use std::io::Write;
            write!(o, "{},{last_t:.4}", n - 1)?;
            for i in 0..BODY {
                let p = joints.get(i).copied().flatten().unwrap_or([f32::NAN; 3]);
                write!(o, ",{:.4},{:.4},{:.4}", p[0], p[1], p[2])?;
            }
            writeln!(o)?;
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
    Ok(())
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

    /// Runs a `--record` file through calibration and solver without camera, GPU or SteamVR:
    /// FBT_REC=in.txt FBT_OUT=out.csv cargo test --release replay -- --ignored --nocapture
    /// Writes time, then x y z of 23 joints and the directions of hips, chest and feet in SteamVR raw space (Unity axes).
    #[test]
    #[ignore]
    fn replay() {
        use std::io::Write;
        let text = std::fs::read_to_string(std::env::var("FBT_REC").unwrap()).unwrap();
        let mut out = std::io::BufWriter::new(
            std::fs::File::create(std::env::var("FBT_OUT").unwrap()).unwrap(),
        );
        let a = Args::parse_from(["fbt"]);
        let lens = solve::Lens::parse(&std::fs::read_to_string("lens.conf").unwrap()).unwrap();
        let cam = solve::Camera::from_lens(1280, 720, &lens);
        let height = settings(&a).user_height;
        let (mut calib, mut body) = (calib::Calib::new(), Body::new(&a, shape(&a).unwrap()));
        let t0 = Instant::now() + Duration::from_secs(1);
        let mut last = 0.0;
        let mut spent = Duration::ZERO;
        let mut floor = None;
        for l in text.lines() {
            let v: Vec<f64> = l[1..].split_whitespace().flat_map(str::parse).collect();
            let at = t0 + Duration::from_secs_f64(v[0].max(0.0));
            if l.starts_with('H') && v.len() == 4 && v[1].is_finite() {
                calib.push_hmd(at, [v[1] as f32, v[2] as f32, v[3] as f32]);
            } else if l.starts_with('P') && v.len() == 9 {
                let q: [f32; 4] = std::array::from_fn(|i| v[5 + i] as f32);
                match (v[1] as usize, steamvr::front(q)) {
                    (0, Some(f)) => calib.push_facing(at, f),
                    (i @ 1..=2, _) => {
                        let p = std::array::from_fn(|i| v[2 + i] as f32);
                        calib.push_hand(at, i - 1, steamvr::wrist(i - 1, p, q))
                    }
                    _ => {}
                }
            } else if l.starts_with('F') && v.len() == 94 {
                let started = Instant::now();
                let dt = ((v[1] - last) as f32).clamp(0.0, 0.2);
                last = v[1];
                let k: Vec<_> = v[2..]
                    .chunks(4)
                    .map(|c| pose::Keypoint {
                        u: c[0] as f32,
                        v: c[1] as f32,
                        z: c[2] as f32,
                        score: c[3] as f32,
                    })
                    .collect();
                let mut ideal = k.clone();
                cam.rectify(&mut ideal, &lens, 1280);
                let place = calib.step(dt);
                let now = calib.current.map(|c| c.height(height));
                if now.is_some() != floor.is_some()
                    || now
                        .zip(floor)
                        .is_some_and(|(a, b): (f32, f32)| (a - b).abs() > 0.02)
                {
                    eprintln!(
                        "{:.1} s: camera {:.2} m above the floor",
                        v[0],
                        now.unwrap_or(0.0)
                    );
                    floor = now;
                }
                if let Some(r) = eyes(&k, &ideal, &cam, (1280, 720)) {
                    calib.push_head(at, r);
                }
                let anchor = anchor(&calib, place, at, height);
                if std::env::var_os("FBT_LOG").is_some() {
                    eprintln!("T {:.2}", v[0]);
                }
                let j = body.solve(&mut ideal, &cam, height, anchor, a.thr, dt);
                spent = spent.max(started.elapsed());
                if let (Some(j), Some(c)) = (j, place) {
                    let f = c.to_world();
                    write!(out, "{:.4}", v[0]).unwrap();
                    for p in j {
                        let p = p.map_or([f32::NAN; 3], &f);
                        write!(out, ",{:.4},{:.4},{:.4}", p[0], p[1], p[2]).unwrap();
                    }
                    for v in body.facing(&f).unwrap_or([[f32::NAN; 3]; 4]) {
                        write!(out, ",{:.4},{:.4},{:.4}", v[0], v[1], v[2]).unwrap();
                    }
                    writeln!(out).unwrap();
                }
            }
        }
        eprintln!("slowest frame {:.1} ms", spent.as_secs_f32() * 1e3);
        if let Some(c) = calib.current {
            let f = c.to_world();
            let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            eprintln!("camera at {:?}, axes {:?}", f([0.0; 3]), axes.map(&f));
        }
    }
}
