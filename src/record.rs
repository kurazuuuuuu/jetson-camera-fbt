//! Recordings: one folder per start, with everything that `fbt replay` needs to run the same frames
//! through the solver again.
//!
//! Writing has its own thread. The disk is a network drive that waits for ever while its server is
//! away, and tracking must not wait with it.
use crate::image::Crop;
use crate::pose::Keypoint;
use crate::session::{self, Start};
use crate::steamvr::{version_text, Packet, TRACKERS};
use crate::tracking::{Input, Output, Trackers, BODY};
use std::fmt::{Display, Write as _};
use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

pub const SESSION: &str = "session.conf";
/// In the order in which they are written. If the program is killed in between, the later ones are
/// shorter, and everything that a frame in them needs is there.
pub const DEVICES: &str = "devices.csv";
pub const EVENTS: &str = "events.csv";
pub const POSES: &str = "poses.csv";
pub const TRACKER_POSES: &str = "trackers.csv";

/// Events that are part of the input: a replay repeats them.
pub const SIZE: &str = "picture_size";
pub const SETTINGS: &str = "settings";
pub const LENS: &str = "lens";
pub const REALIGN: &str = "realign";
/// The last line of a recording that did not break off.
pub const END: &str = "end";

const FLUSH: Duration = Duration::from_millis(500);
/// Rows waiting for the disk, bytes. This much is more than ten minutes.
const MAX_WAITING: usize = 64_000_000;
/// For the disk at the end of the program.
const PATIENCE: Duration = Duration::from_secs(2);

const JOINTS: [&str; BODY] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_big_toe",
    "left_small_toe",
    "left_heel",
    "right_big_toe",
    "right_small_toe",
    "right_heel",
];
const SLOTS: [&str; TRACKERS] = [
    "hips",
    "chest",
    "left_foot",
    "right_foot",
    "left_knee",
    "right_knee",
    "left_elbow",
    "right_elbow",
];
const POSE: [&str; 7] = ["x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"];

fn columns(first: &[&str], names: &[&str], values: &[&str]) -> Vec<String> {
    let each = names
        .iter()
        .flat_map(|n| values.iter().map(move |v| format!("{n}_{v}")));
    first.iter().map(|s| s.to_string()).chain(each).collect()
}

pub fn device_columns() -> Vec<String> {
    columns(&["frame", "t_s"], &["hmd", "left", "right"], &POSE)
}

pub fn event_columns() -> Vec<String> {
    columns(&["frame", "t_s", "event", "detail"], &[], &[])
}

pub fn pose_columns() -> Vec<String> {
    let first = [
        "frame",
        "t_s",
        "camera_t_s",
        "submitted_t_s",
        "ready_t_s",
        "crop_x0_px",
        "crop_y0_px",
        "crop_step",
    ];
    columns(&first, &JOINTS, &["u_px", "v_px", "z_m", "score"])
}

pub fn tracker_columns() -> Vec<String> {
    columns(&["frame", "t_s", "floor_y_m", "stand"], &SLOTS, &POSE)
}

pub fn joint_columns() -> Vec<String> {
    columns(&["frame", "t_s", "space"], &JOINTS, &["x_m", "y_m", "z_m"])
}

/// A line of a CSV file. Numbers get as many digits as it takes to read the same value again.
pub struct Line(String);

impl Line {
    pub fn new(frame: u64, t: Duration) -> Self {
        let mut l = Self(frame.to_string());
        l.time(t);
        l
    }

    pub fn add(&mut self, v: impl Display) {
        let _ = write!(self.0, ",{v}");
    }

    pub fn time(&mut self, t: Duration) {
        self.maybe(Some([seconds(t)]));
    }

    /// Empty fields for a value that is not known.
    pub fn maybe<const N: usize>(&mut self, v: Option<[impl Display; N]>) {
        match v {
            Some(v) => v.into_iter().for_each(|v| self.add(v)),
            None => self.0 += &",".repeat(N),
        }
    }

    fn text(&mut self, v: &str) {
        if v.contains([',', '"', '\n', '\r']) {
            self.add(format_args!("\"{}\"", v.replace('"', "\"\"")));
        } else {
            self.add(v);
        }
    }

    pub fn end(mut self) -> String {
        self.0.push('\n');
        self.0
    }
}

fn seconds(t: Duration) -> String {
    format!("{}.{:09}", t.as_secs(), t.subsec_nanos())
}

/// `t` is when the sending thread got the poses.
pub fn tracker_line(frame: u64, t: Duration, o: &Trackers) -> String {
    let mut l = Line::new(frame, t);
    l.maybe(o.floor.map(|y| [y, o.stand]));
    o.poses.iter().for_each(|p| l.maybe(*p));
    l.end()
}

fn device_line(frame: u64, t0: Instant, p: &Packet) -> String {
    let mut l = Line::new(frame, p.at - t0);
    for d in &p.devices {
        l.maybe(d.map(|d| d.pos));
        l.maybe(d.map(|d| d.rot).filter(|r| *r != [0.0; 4]));
    }
    l.end()
}

fn event_line(frame: u64, t: Duration, event: &str, detail: &str) -> String {
    let mut l = Line::new(frame, t);
    l.add(event);
    l.text(detail);
    l.end()
}

/// Everything about one frame. The writing thread makes text of it.
struct Row {
    frame: u64,
    at: Instant,
    camera_t: f64,
    given: Option<(Crop, Instant)>,
    ready: Instant,
    keypoints: Option<[Keypoint; BODY]>,
    depth: bool,
    packets: Vec<Packet>,
    events: Vec<(&'static str, String)>,
    sent: Instant,
    trackers: Trackers,
}

impl Row {
    fn size(&self) -> usize {
        let text: usize = self.events.iter().map(|e| e.1.len() + 40).sum();
        size_of::<Self>() + size_of::<Packet>() * self.packets.len() + text
    }

    fn pose_line(&self, t0: Instant) -> String {
        let mut l = Line::new(self.frame, self.at - t0);
        l.add(self.camera_t);
        l.maybe(self.given.map(|(_, submitted)| [seconds(submitted - t0)]));
        l.time(self.ready - t0);
        l.maybe(self.given.map(|(c, _)| [c.x0, c.y0, c.step]));
        for i in 0..BODY {
            let k = self.keypoints.map(|k| k[i]);
            l.maybe(k.map(|k| [k.u, k.v]));
            l.maybe(k.filter(|_| self.depth).map(|k| [k.z]));
            l.maybe(k.map(|k| [k.score]));
        }
        l.end()
    }
}

/// Writes the frames of a run down. The first one opens the recording, so that a start that fails
/// leaves nothing behind.
pub struct Recorder {
    disk: Disk,
    dir: PathBuf,
    /// Where the recording comes from, as `Start::to_text` wants it.
    about: Vec<(&'static str, String)>,
    start: Start,
    /// Whether the network tells depths.
    depth: bool,
    /// When the program started; all times count from here.
    t0: Instant,
    frame: u64,
    size: Option<(usize, usize)>,
    /// Of the driver.
    version: Option<u32>,
}

impl Recorder {
    pub fn new(
        disk: Disk,
        dir: PathBuf,
        mut about: Vec<(&'static str, String)>,
        start: Start,
        depth: bool,
        t0: Instant,
    ) -> Self {
        about.insert(
            0,
            ("started", session::date(SystemTime::now() - t0.elapsed())),
        );
        Self {
            disk,
            dir,
            about,
            start,
            depth,
            t0,
            frame: 0,
            size: None,
            version: None,
        }
    }

    /// Call for every frame, also without a person. `given` is what the network got to see and when,
    /// `sent` when the trackers were handed over.
    pub fn frame(&mut self, i: &Input, given: Option<(Crop, Instant)>, o: &Output, sent: Instant) {
        if self.frame == 0 {
            // The web page may have changed them while the networks were loading.
            (self.start.settings, self.start.lens) = (i.settings, i.lens);
            let conf = self.start.to_text(&self.about);
            self.disk.open(self.dir.clone(), conf, self.t0);
        }
        let row = Row {
            frame: self.frame,
            at: i.at,
            camera_t: i.camera_t,
            given,
            ready: i.ready,
            keypoints: i.keypoints.first_chunk().copied(),
            depth: self.depth,
            packets: i.packets.to_vec(),
            events: self
                .changes(i)
                .into_iter()
                .chain(o.events.clone())
                .collect(),
            sent,
            trackers: o.trackers,
        };
        self.disk.row(row);
        self.frame += 1;
    }

    /// What is different from the frame before.
    fn changes(&mut self, i: &Input) -> Vec<(&'static str, String)> {
        let mut out = vec![];
        if self.size.replace(i.size) != Some(i.size) {
            out.push((SIZE, format!("{}x{}", i.size.0, i.size.1)));
        }
        if std::mem::replace(&mut self.start.settings, i.settings) != i.settings {
            out.push((SETTINGS, i.settings.to_text().replace('\n', " ")));
        }
        if std::mem::replace(&mut self.start.lens, i.lens) != i.lens {
            out.push((LENS, i.lens.map_or(String::new(), |l| l.to_text())));
        }
        if i.realign {
            out.push((REALIGN, String::new()));
        }
        for p in i.packets {
            if self.version.replace(p.version) != Some(p.version) {
                out.push(("driver", version_text(p.version)));
            }
        }
        out
    }
}

/// The writing thread's end for everybody else. Nothing here waits for the disk.
#[derive(Clone)]
pub struct Disk {
    jobs: Sender<Job>,
    /// Bytes of rows that are not written yet.
    waiting: Arc<AtomicUsize>,
    /// A recording is open or may still be opened.
    recording: Arc<AtomicBool>,
}

enum Job {
    /// Replaces a small file.
    Save(PathBuf, String),
    Open(PathBuf, String, Instant),
    Row(Box<Row>),
    /// Something the program said.
    Message(Instant, String),
    /// Closes the recording, for this reason, and tells when that is done.
    End(Instant, String, Option<Sender<()>>),
}

impl Disk {
    pub fn start() -> Self {
        let (jobs, rx) = channel();
        let disk = Self {
            jobs,
            waiting: Arc::default(),
            recording: Arc::new(AtomicBool::new(true)),
        };
        let (waiting, recording) = (disk.waiting.clone(), disk.recording.clone());
        std::thread::spawn(move || work(rx, &waiting, &recording));
        disk
    }

    pub fn save(&self, path: &Path, text: String) {
        self.send(Job::Save(path.into(), text));
    }

    /// False once a recording had to be given up.
    pub fn recording(&self) -> bool {
        self.recording.load(Relaxed)
    }

    fn open(&self, dir: PathBuf, conf: String, t0: Instant) {
        self.send(Job::Open(dir, conf, t0));
    }

    fn row(&self, r: Row) {
        if !self.recording() {
            return;
        }
        let size = r.size();
        if self.waiting.fetch_add(size, Relaxed) + size > MAX_WAITING {
            // What is waiting already is still written. One without a hole is better than a longer one.
            self.recording.store(false, Relaxed);
            let why = "the disk is too slow";
            self.end(why, None);
            eprintln!("recording stopped, tracking goes on: {why}");
            return;
        }
        self.send(Job::Row(Box::new(r)));
    }

    /// Ends the recording. Waits until everything is written, but not for ever.
    pub fn finish(&self, why: &str) {
        if !self.close(why, PATIENCE) {
            eprintln!("the disk does not answer; the last settings and frames may be lost");
        }
    }

    /// Whether everything was written within this time.
    pub fn close(&self, why: &str, patience: Duration) -> bool {
        let (tx, done) = channel();
        self.end(why, Some(tx));
        done.recv_timeout(patience).is_ok()
    }

    fn end(&self, why: &str, done: Option<Sender<()>>) {
        // Both clocks, to find the place in the PC's logs even after the time was corrected.
        let why = format!("{why}; {}", session::date(SystemTime::now()));
        self.send(Job::End(Instant::now(), why, done));
    }

    fn send(&self, j: Job) {
        // Fails only if the thread is gone, which is no reason to stop tracking.
        let _ = self.jobs.send(j);
    }
}

/// Who wants to know what the program says.
static LISTENER: Mutex<Option<Disk>> = Mutex::new(None);

/// From now on, what the program says also goes into the recording, and so do panics.
pub fn listen(d: &Disk) {
    *LISTENER.lock().unwrap() = Some(d.clone());
    let usual = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |p| {
        usual(p);
        note(p.to_string());
    }));
}

/// What `eprintln!` does in this program.
pub fn say(text: String) {
    // Messages are not worth failing for: the usual macro panics when the terminal is gone.
    let _ = writeln!(std::io::stderr(), "{text}");
    note(text);
}

fn note(text: String) {
    if let Ok(Some(d)) = LISTENER.lock().as_deref() {
        d.send(Job::Message(Instant::now(), text));
    }
}

/// The recording as the writing thread sees it.
enum State {
    /// With what the program said so far.
    Waiting(Vec<(Instant, String)>),
    Open(Files),
    Closed,
}

struct Files {
    t0: Instant,
    /// Number of the frame that is under way.
    frame: u64,
    /// In the order of `NAMES`.
    parts: [Part; 4],
}

const NAMES: [&str; 4] = [DEVICES, EVENTS, POSES, TRACKER_POSES];

/// One file of a recording.
struct Part {
    file: File,
    /// Not written yet.
    text: String,
    /// Bytes that are safe.
    safe: u64,
}

impl Part {
    fn create(dir: &Path, name: &str, text: String) -> std::io::Result<Self> {
        Ok(Self {
            file: File::create(dir.join(name))?,
            text,
            safe: 0,
        })
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.text.is_empty() {
            return Ok(());
        }
        let written = self.file.write_all(self.text.as_bytes());
        // Only this tells when the network drive is full: it takes the text first and stores it later.
        let r = written.and_then(|_| self.file.sync_data());
        match r {
            Ok(()) => {
                self.safe += self.text.len() as u64;
                self.text.clear();
            }
            // A part of the text may be there, with a hole before it.
            Err(_) => _ = self.file.set_len(self.safe),
        }
        r
    }
}

impl Files {
    fn create(dir: &Path, conf: String, t0: Instant) -> std::io::Result<Self> {
        if let Some(above) = dir.parent() {
            std::fs::create_dir_all(above)?;
        }
        // Fails if it exists: nothing is ever overwritten.
        std::fs::create_dir(dir)?;
        // Without all of its files, it must not pass for a recording.
        Self::fill(dir, conf, t0).inspect_err(|_| _ = std::fs::remove_dir_all(dir))
    }

    fn fill(dir: &Path, conf: String, t0: Instant) -> std::io::Result<Self> {
        Part::create(dir, SESSION, conf)?.flush()?;
        let heads = [
            device_columns(),
            event_columns(),
            pose_columns(),
            tracker_columns(),
        ];
        let mut parts = vec![];
        for (name, head) in NAMES.iter().zip(heads) {
            parts.push(Part::create(dir, name, head.join(",") + "\n")?);
        }
        let mut f = Self {
            t0,
            frame: 0,
            parts: parts.try_into().ok().expect("four names"),
        };
        f.flush()?;
        Ok(f)
    }

    fn row(&mut self, r: &Row) {
        let [devices, events, poses, trackers] = &mut self.parts;
        for p in &r.packets {
            devices.text += &device_line(r.frame, self.t0, p);
        }
        for (what, detail) in &r.events {
            events.text += &event_line(r.frame, r.ready - self.t0, what, detail);
        }
        poses.text += &r.pose_line(self.t0);
        trackers.text += &tracker_line(r.frame, r.sent - self.t0, &r.trackers);
        self.frame = r.frame + 1;
    }

    fn event(&mut self, at: Instant, what: &str, detail: &str) {
        self.parts[1].text += &event_line(self.frame, at - self.t0, what, detail);
    }

    /// One after the other, so that what a frame needs is safe before the frame is.
    fn flush(&mut self) -> std::io::Result<()> {
        self.parts.iter_mut().try_for_each(Part::flush)
    }
}

/// The writing thread.
fn work(jobs: Receiver<Job>, waiting: &AtomicUsize, recording: &AtomicBool) {
    let mut state = State::Waiting(vec![]);
    let mut flush = Instant::now();
    loop {
        let job = match &state {
            State::Open(_) => jobs.recv_timeout(flush.saturating_duration_since(Instant::now())),
            _ => jobs.recv().map_err(|_| RecvTimeoutError::Disconnected),
        };
        let r = match job {
            Ok(j) => handle(j, &mut state, waiting),
            Err(RecvTimeoutError::Timeout) => Ok(()),
            Err(RecvTimeoutError::Disconnected) => return,
        };
        let r = r.and_then(|_| match &mut state {
            State::Open(f) if Instant::now() >= flush => {
                flush = Instant::now() + FLUSH;
                f.flush()
            }
            _ => Ok(()),
        });
        if let Err(e) = r {
            state = State::Closed;
            recording.store(false, Relaxed);
            eprintln!("recording stopped, tracking goes on: {e}");
        }
    }
}

/// Writes a new file and puts it in place of the old one, so that a power cut leaves the old or the new one.
fn replace(path: &Path, text: &str) -> std::io::Result<()> {
    let new = path.with_extension("new.conf");
    let mut f = File::create(&new)?;
    f.write_all(text.as_bytes())?;
    f.sync_all()?;
    std::fs::rename(new, path)
}

fn handle(j: Job, state: &mut State, waiting: &AtomicUsize) -> std::io::Result<()> {
    match (j, &mut *state) {
        (Job::Save(path, text), _) => {
            if let Err(e) = replace(&path, &text) {
                eprintln!("saving {}: {e}", path.display());
            }
        }
        (Job::Open(dir, conf, t0), State::Waiting(said)) => {
            let mut f = Files::create(&dir, conf, t0)?;
            for (at, text) in said {
                f.event(*at, "message", text);
            }
            *state = State::Open(f);
        }
        (Job::Row(r), s) => {
            waiting.fetch_sub(r.size(), Relaxed);
            if let State::Open(f) = s {
                f.row(&r);
            }
        }
        (Job::Message(at, text), State::Open(f)) => f.event(at, "message", &text),
        (Job::Message(at, text), State::Waiting(said)) => said.push((at, text)),
        (Job::End(at, why, done), s) => {
            if let State::Open(f) = s {
                f.event(at, END, &why);
                if let Err(e) = f.flush() {
                    eprintln!("the end of the recording is missing: {e}");
                }
            }
            *state = State::Closed;
            // Nobody may be waiting any more.
            let _ = done.map(|d| d.send(()));
        }
        (Job::Open(..) | Job::Message(..), _) => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testrun::{long_ago, setup, shots, Plan, PATIENT};

    fn recorder(disk: &Disk, name: &str) -> Recorder {
        let dir = format!("fbt-{}-record-{name}", std::process::id());
        let start = Start {
            setup: setup(),
            settings: Default::default(),
            lens: None,
        };
        let dir = std::env::temp_dir().join(dir).join("recording");
        Recorder::new(disk.clone(), dir, vec![], start, false, long_ago())
    }

    fn frames(r: &mut Recorder, o: &Output) {
        for s in shots(&Plan::quiet(1.0), r.t0) {
            r.frame(&s.input(), None, o, s.ready);
        }
    }

    fn read(r: &Recorder, name: &str) -> String {
        std::fs::read_to_string(r.dir.join(name)).unwrap()
    }

    fn clean(r: Recorder) {
        std::fs::remove_dir_all(r.dir.parent().unwrap()).unwrap();
    }

    #[test]
    fn one_line_per_frame_and_packet() {
        let disk = Disk::start();
        let mut r = recorder(&disk, "lines");
        // The networks are still loading.
        assert!(!r.dir.exists());
        listen(&disk);
        say("a, \"b\"\nc".into());
        frames(&mut r, &Output::default());
        let _ = std::panic::catch_unwind(|| panic!("too bad"));
        assert!(disk.close("done", PATIENT));
        let poses = read(&r, POSES);
        assert_eq!(poses.lines().count(), 41);
        let row: Vec<_> = poses.lines().nth(1).unwrap().split(',').collect();
        assert_eq!(row.len(), pose_columns().len());
        // Neither a crop nor depths were given.
        let empty = |c: &str| row[pose_columns().iter().position(|n| n == c).unwrap()].is_empty();
        assert!(empty("submitted_t_s") && empty("crop_x0_px") && empty("nose_z_m"));
        assert!(!empty("nose_v_px") && !empty("nose_score"));
        assert_eq!(read(&r, TRACKER_POSES).lines().count(), 41);
        assert!(read(&r, DEVICES).lines().count() > 90);
        let events = read(&r, EVENTS);
        assert!(
            events.contains(",message,\"a, \"\"b\"\"\nc\"\n"),
            "{events}"
        );
        assert!(
            events.contains("panicked at") && events.contains("too bad"),
            "{events}"
        );
        assert!(events.lines().last().unwrap().contains(",end,done; 20"));
        assert!(read(&r, SESSION).starts_with("format=1\nstarted=20"));
        clean(r);
    }

    #[test]
    fn every_time_has_its_column() {
        let disk = Disk::start();
        let mut r = recorder(&disk, "times");
        let s = &shots(&Plan::quiet(1.0), r.t0)[5];
        let later = |ms| s.at + Duration::from_millis(ms);
        let crop = Crop {
            x0: 12.5,
            y0: -3.0,
            step: 1.25,
        };
        let i = Input {
            ready: later(20),
            ..s.input()
        };
        r.frame(&i, Some((crop, later(4))), &Output::default(), later(21));
        assert!(disk.close("done", PATIENT));
        let poses = read(&r, POSES);
        let row: Vec<_> = poses.lines().nth(1).unwrap().split(',').collect();
        let t = |ms| seconds(later(ms) - r.t0);
        let camera_t = s.camera_t.to_string();
        let want = ["0", &t(0), &camera_t, &t(4), &t(20), "12.5", "-3", "1.25"];
        assert_eq!(row[..8], want, "{:?}", &pose_columns()[..8]);
        let trackers = read(&r, TRACKER_POSES);
        assert!(trackers
            .lines()
            .nth(1)
            .unwrap()
            .starts_with(&format!("0,{},", t(21))));
        clean(r);
    }

    /// macOS has no /dev/full.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_failed_write_leaves_no_later_file_ahead() {
        // The first says at once that it is full, the second only when asked whether all is safe.
        for bad in ["/dev/full", "/dev/null"] {
            let disk = Disk::start();
            let r = recorder(&disk, "full");
            let mut f = Files::create(&r.dir, "format=1\n".into(), r.t0).unwrap();
            f.parts[2].file = File::options().write(true).open(bad).unwrap();
            f.parts.iter_mut().for_each(|p| p.text += "x\n");
            assert!(f.flush().is_err(), "{bad}");
            // A network drive keeps files that are still open.
            drop(f);
            let rows = NAMES.map(|n| read(&r, n).lines().count() - 1);
            assert_eq!(rows, [1, 1, 0, 0], "{bad}");
            clean(r);
        }
    }

    #[test]
    fn a_recording_that_cannot_be_opened_leaves_nothing() {
        // The folder can still be made, but the names of its files are too long for the system.
        let top = std::env::temp_dir().join(format!("fbt-{}-long", std::process::id()));
        let mut dir = top.clone();
        while dir.as_os_str().len() < 4085 {
            let left = 4085 - dir.as_os_str().len();
            dir.push("x".repeat(if left < 210 { left.max(2) - 1 } else { 100 }));
        }
        assert!(Files::create(&dir, String::new(), long_ago()).is_err());
        assert!(dir.parent().unwrap().exists() && !dir.exists());
        std::fs::remove_dir_all(&top).unwrap();
    }

    #[test]
    fn a_start_without_frames_leaves_nothing() {
        let disk = Disk::start();
        let r = recorder(&disk, "nothing");
        assert!(disk.close("error", PATIENT));
        assert!(!r.dir.parent().unwrap().exists());
    }

    #[test]
    fn nothing_is_overwritten() {
        let disk = Disk::start();
        let mut r = recorder(&disk, "exists");
        std::fs::create_dir_all(&r.dir).unwrap();
        frames(&mut r, &Output::default());
        assert!(disk.close("done", PATIENT));
        assert!(!disk.recording());
        assert_eq!(std::fs::read_dir(&r.dir).unwrap().count(), 0);
        clean(r);
    }

    #[test]
    fn a_slow_disk_ends_the_recording_without_a_hole() {
        let (jobs, rx) = channel();
        let disk = Disk {
            jobs,
            waiting: Arc::default(),
            recording: Arc::new(AtomicBool::new(true)),
        };
        let mut r = recorder(&disk, "slow");
        // Big frames, so that a few are enough.
        let o = Output {
            events: vec![("test", "x".repeat(3_000_000))],
            ..Default::default()
        };
        frames(&mut r, &o);
        assert!(!disk.recording());
        let asked = Instant::now();
        disk.finish("done");
        assert!((2..4).contains(&asked.elapsed().as_secs()));
        // It answers again.
        let (waiting, recording) = (disk.waiting.clone(), disk.recording.clone());
        drop(disk);
        r.disk = Disk::start();
        work(rx, &waiting, &recording);
        let poses = read(&r, POSES);
        let numbers: Vec<_> = poses.lines().skip(1).map(|l| l.split(',').next()).collect();
        assert!((15..25).contains(&numbers.len()));
        assert!((0..)
            .zip(&numbers)
            .all(|(i, n)| *n == Some(&*i.to_string())));
        let events = read(&r, EVENTS);
        assert!(events
            .lines()
            .last()
            .unwrap()
            .contains(",end,the disk is too slow; "));
        clean(r);
    }
}
