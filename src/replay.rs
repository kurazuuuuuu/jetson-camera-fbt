//! `fbt replay`: runs a recording through the solver of this program, without camera, network or
//! SteamVR.
use crate::pose::Keypoint;
use crate::record::{self, Line};
use crate::session::{self, Start};
use crate::shape::Shape;
use crate::solve::{Lens, V3};
use crate::steamvr::{Device, Packet};
use crate::tracking::{to_preview, Input, Output, Tracking, BODY};
use anyhow::{bail, ensure, Context, Result};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{Duration, Instant};

#[derive(clap::Args, Default)]
pub struct Args {
    /// Folder of the recording
    recording: PathBuf,
    /// Where to write trackers.csv and joints.csv; `replay` in the recording if omitted
    #[arg(long)]
    out: Option<PathBuf>,
    /// Use the body proportions in this file instead of the recorded ones
    #[arg(long)]
    body: Option<PathBuf>,
    /// Fail unless the trackers are exactly the recorded ones. Writes files only with --out
    #[arg(long)]
    check: bool,
}

pub fn run(a: &Args) -> Result<()> {
    let mut start = read_start(&a.recording)?;
    if let Some(p) = &a.body {
        let text = std::fs::read_to_string(p).with_context(|| format!("{}", p.display()))?;
        let shape = Shape::parse(&text).map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))?;
        start.setup.shape = shape;
    }
    let mut files = match (&a.out, a.check) {
        (None, true) => None,
        (out, _) => Some(Files::create(&match out {
            Some(p) => p.clone(),
            None => a.recording.join("replay"),
        })?),
    };
    let mut check = a.check.then(|| Check::open(&a.recording)).transpose()?;
    let mut player = Player::open(&a.recording, start)?;
    let mut frames = 0;
    while let Some(p) = player.next()? {
        for (what, detail) in &p.out.events {
            eprintln!(
                "{:.1} s, frame {}: {what} {detail}",
                p.at.as_secs_f64(),
                p.frame
            );
        }
        let trackers = record::tracker_line(p.frame, p.sent, &p.out.trackers);
        if let Some(c) = &mut check {
            c.compare(&trackers)?;
        }
        if let Some(f) = &mut files {
            f.write(&p, &trackers)?;
        }
        frames += 1;
    }
    if let Some(f) = files {
        f.finish()?;
    }
    eprintln!("{frames} frames");
    for l in player.uneven()? {
        eprintln!("{l}");
    }
    if !player.end.is_some() {
        eprintln!("the recording breaks off: the program was killed or lost its disk");
    }
    check.map_or(Ok(()), |c| c.finish(player.end.is_some()))
}

fn read_start(dir: &Path) -> Result<Start> {
    let p = dir.join(record::SESSION);
    let text = std::fs::read_to_string(&p).with_context(|| format!("{}", p.display()))?;
    let (start, warnings) = Start::parse(&text).with_context(|| format!("{}", p.display()))?;
    for w in warnings {
        eprintln!("{}: {w}", record::SESSION);
    }
    let value = |key: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(key)?.strip_prefix('='))
    };
    for key in ["estimated", "unknown", "limits"] {
        if let Some(v) = value(key).filter(|v| !v.is_empty()) {
            eprintln!("{key}: {v}");
        }
    }
    let (_, mine) = session::PROGRAM[1];
    if let Some(v) = value("source").filter(|v| *v != mine) {
        eprintln!("recorded by another version of the program (source {v}, this is {mine})");
    }
    Ok(start)
}

/// One frame, played again. Times count from the start of the recording.
struct Played {
    frame: u64,
    at: Duration,
    /// When the trackers were handed over. Only a clock can tell, so it is the recorded time.
    sent: Duration,
    out: Output,
    settings: crate::web::Settings,
}

/// Columns of poses.csv that tell a reader about delays and change nothing in a replay. Some
/// recordings do not have them.
const NOT_NEEDED: [&str; 4] = ["submitted_t_s", "crop_x0_px", "crop_y0_px", "crop_step"];

/// Silence from SteamVR that is worth mentioning at the end of a recording.
const SILENT: Duration = Duration::from_secs(1);

struct Player {
    poses: Table,
    devices: Ahead,
    events: Ahead,
    /// Missing in converted recordings.
    sent: Option<Table>,
    tracking: Tracking,
    start: Start,
    size: Option<(usize, usize)>,
    t0: Instant,
    frame: u64,
    /// How many frames there were, if the recording has its last line.
    end: Option<u64>,
}

impl Player {
    fn open(dir: &Path, start: Start) -> Result<Self> {
        let table = |name: &str, columns: Vec<String>| Table::open(&dir.join(name), &columns);
        let sent = dir.join(record::TRACKER_POSES);
        let mut needed = record::pose_columns();
        needed.retain(|c| !NOT_NEEDED.contains(&c.as_str()));
        Ok(Self {
            poses: table(record::POSES, needed)?,
            devices: Ahead::new(table(record::DEVICES, record::device_columns())?)?,
            events: Ahead::new(table(record::EVENTS, record::event_columns())?)?,
            sent: match sent.exists() {
                true => Some(Table::open(&sent, &record::tracker_columns()[..2])?),
                false => None,
            },
            tracking: Tracking::new(start.setup),
            start,
            size: None,
            // Only differences matter.
            t0: Instant::now(),
            frame: 0,
            end: None,
        })
    }

    fn next(&mut self) -> Result<Option<Played>> {
        let Some(row) = self.poses.next()? else {
            // What is left belongs to no frame, except for the last line.
            while let Some(e) = self.events.next_until(u64::MAX)? {
                if e[2] == record::END {
                    self.end = number(&e[0])?;
                }
            }
            return Ok(None);
        };
        let mut row = row.iter().map(String::as_str);
        let mut field = || row.next().unwrap_or_default();
        let frame: u64 = number(field())?.context("no frame")?;
        ensure!(
            frame == self.frame,
            "{}: frame {frame} comes where {} should be",
            record::POSES,
            self.frame
        );
        self.frame += 1;
        let at = time(field())?.context("no time")?;
        let camera_t = number(field())?.context("no camera time")?;
        // Old recordings do not have it.
        let ready = time(field())?.unwrap_or(at);
        let mut keypoints = Vec::with_capacity(BODY);
        for _ in 0..BODY {
            let [u, v, z, score] = [(); 4].map(|_| number(field()));
            if let (Some(u), Some(v), Some(score)) = (u?, v?, score?) {
                let z = z?.unwrap_or(0.0);
                keypoints.push(Keypoint { u, v, z, score });
            }
        }
        ensure!(
            [0, BODY].contains(&keypoints.len()),
            "{}: frame {frame} lacks some joints",
            record::POSES
        );
        let realign = self.inputs(frame)?;
        let mut packets = vec![];
        while let Some(d) = self.devices.next_until(frame)? {
            packets.push(packet(&d, self.t0).context(record::DEVICES)?);
        }
        let sent = match &mut self.sent {
            Some(t) => t.next()?.map(|r| time(&r[1])).transpose()?.flatten(),
            None => None,
        };
        let out = self.tracking.step(&Input {
            at: self.t0 + at,
            camera_t,
            ready: self.t0 + ready,
            size: self.size.context("the size of the picture is not known")?,
            keypoints: &keypoints,
            packets: &packets,
            realign,
            settings: self.start.settings,
            lens: self.start.lens,
        });
        Ok(Some(Played {
            frame,
            at,
            sent: sent.unwrap_or(ready),
            out,
            settings: self.start.settings,
        }))
    }

    /// Where files end that should end at the same place. Call after the last frame.
    fn uneven(&mut self) -> Result<Vec<String>> {
        while self.devices.next_until(u64::MAX)?.is_some() {}
        let (mut out, mut counts) = (vec![], vec![]);
        if let Some(t) = &mut self.sent {
            while t.next()?.is_some() {}
            counts.push((record::TRACKER_POSES, t.end()?.0));
        }
        counts.extend(self.end.map(|n| (record::EVENTS, n)));
        for (name, n) in counts.into_iter().filter(|(_, n)| *n != self.frame) {
            out.push(format!(
                "{} ends after {} frames, {name} after {n}",
                record::POSES,
                self.frame
            ));
        }
        let (_, poses) = self.poses.end()?;
        let (_, devices) = self.devices.table.end()?;
        if poses.abs_diff(devices) > SILENT {
            out.push(format!(
                "{} ends at {:.1} s, {} at {:.1} s: SteamVR was silent, or a part is missing",
                record::POSES,
                poses.as_secs_f64(),
                record::DEVICES,
                devices.as_secs_f64()
            ));
        }
        Ok(out)
    }

    /// Repeats what else was done to the program up to this frame. Returns whether somebody asked to
    /// find the camera again.
    fn inputs(&mut self, frame: u64) -> Result<bool> {
        let mut realign = false;
        while let Some(e) = self.events.next_until(frame)? {
            let (what, detail) = (e[2].as_str(), e[3].as_str());
            let bad = || format!("{}: {what} {detail}", record::EVENTS);
            match what {
                record::SIZE => {
                    let (w, h) = detail.split_once('x').with_context(bad)?;
                    let size = (w.parse().with_context(bad)?, h.parse().with_context(bad)?);
                    self.size = Some(size);
                }
                record::SETTINGS => self.start.settings.apply(&detail.replace(' ', "\n")),
                record::LENS if detail.is_empty() => self.start.lens = None,
                record::LENS => self.start.lens = Some(Lens::parse(detail).with_context(bad)?),
                record::REALIGN => realign = true,
                // Not an input: it follows from the rest, or tells a reader what happened.
                _ => {}
            }
        }
        Ok(realign)
    }
}

fn packet(row: &[String], t0: Instant) -> Result<Packet> {
    let mut v = row[2..].iter().map(|f| number::<f32>(f));
    let mut next = || v.next().context("too few fields")?;
    let mut devices = [None; 3];
    for (what, d) in (0..).zip(&mut devices) {
        let (pos, rot) = (
            [next()?, next()?, next()?],
            [next()?, next()?, next()?, next()?],
        );
        if let [Some(x), Some(y), Some(z)] = pos {
            *d = Some(Device {
                what,
                pos: [x, y, z],
                rot: rot.map(Option::unwrap_or_default),
            });
        }
    }
    Ok(Packet {
        at: t0 + time(&row[1])?.context("no time")?,
        version: 0,
        devices,
    })
}

/// None for an empty field.
fn number<T: FromStr>(s: &str) -> Result<Option<T>> {
    if s.is_empty() {
        return Ok(None);
    }
    s.parse()
        .map(Some)
        .ok()
        .with_context(|| format!("not a number: {s}"))
}

/// Seconds, exact to the nanosecond.
fn time(s: &str) -> Result<Option<Duration>> {
    if s.is_empty() {
        return Ok(None);
    }
    let (secs, part) = s.split_once('.').unwrap_or((s, ""));
    let nanos = format!("{part:0<9}");
    match (secs.parse(), nanos.parse()) {
        (Ok(s), Ok(n)) if nanos.len() == 9 => Ok(Some(Duration::new(s, n))),
        _ => bail!("not a time: {s}"),
    }
}

/// Rows of a CSV file with the wanted columns, wherever they are in it. The first two are always
/// the frame and the time.
struct Table {
    file: BufReader<File>,
    name: String,
    line: usize,
    head: String,
    at: Vec<usize>,
    /// The first two fields of the last row.
    last: Option<[String; 2]>,
}

impl Table {
    fn open(path: &Path, columns: &[String]) -> Result<Self> {
        let name = path.display().to_string();
        let file = File::open(path).with_context(|| name.clone())?;
        let mut t = Self {
            file: BufReader::new(file),
            name,
            line: 0,
            head: String::new(),
            at: vec![],
            last: None,
        };
        t.head = t.raw()?.with_context(|| format!("{} is empty", t.name))?;
        let head = split(&t.head);
        for c in columns {
            let i = head.iter().position(|h| h == c);
            t.at.push(i.with_context(|| format!("{}: no column {c}", t.name))?);
        }
        Ok(t)
    }

    /// A record as it is in the file. One that does not end was cut off, maybe inside a letter, and is
    /// left out.
    fn raw(&mut self) -> Result<Option<String>> {
        let mut r = vec![];
        loop {
            let n = self.file.read_until(b'\n', &mut r);
            if n.with_context(|| self.name.clone())? == 0 || !r.ends_with(b"\n") {
                return Ok(None);
            }
            self.line += 1;
            // A line break between quotes belongs to the text.
            if r.iter().filter(|c| **c == b'"').count() % 2 == 0 {
                let r = String::from_utf8_lossy(&r);
                return Ok(Some(r.trim_end_matches(['\n', '\r']).into()));
            }
        }
    }

    /// How many frames there are up to the last row, and its time.
    fn end(&self) -> Result<(u64, Duration)> {
        let Some([frame, t]) = &self.last else {
            return Ok((0, Duration::ZERO));
        };
        let frames = number::<u64>(frame)?.map_or(0, |f| f + 1);
        Ok((frames, time(t)?.unwrap_or_default()))
    }

    fn next(&mut self) -> Result<Option<Vec<String>>> {
        let Some(r) = self.raw()? else {
            return Ok(None);
        };
        let mut fields = split(&r);
        let row = self
            .at
            .iter()
            .map(|i| fields.get_mut(*i).map(std::mem::take));
        let row: Option<Vec<_>> = row.collect();
        let whole = || format!("{}, line {}: too few fields", self.name, self.line);
        let row = row.with_context(whole)?;
        self.last = row.first_chunk().cloned();
        Ok(Some(row))
    }
}

fn split(record: &str) -> Vec<String> {
    let (mut out, mut field, mut quoted) = (vec![], String::new(), false);
    let mut chars = record.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.next_if_eq(&'"').is_some() => field.push('"'),
            '"' => quoted = !quoted,
            ',' if !quoted => out.push(std::mem::take(&mut field)),
            c => field.push(c),
        }
    }
    out.push(field);
    out
}

/// A table whose rows are taken frame by frame.
struct Ahead {
    table: Table,
    row: Option<Vec<String>>,
}

impl Ahead {
    fn new(mut table: Table) -> Result<Self> {
        let row = table.next()?;
        Ok(Self { table, row })
    }

    /// The next row, if it belongs to `frame` or an earlier one.
    fn next_until(&mut self, frame: u64) -> Result<Option<Vec<String>>> {
        let Some(row) = &self.row else {
            return Ok(None);
        };
        let of: u64 = number(&row[0])?.context("no frame")?;
        if of > frame {
            return Ok(None);
        }
        let next = self.table.next()?;
        Ok(std::mem::replace(&mut self.row, next))
    }
}

/// What a replay writes.
struct Files {
    trackers: BufWriter<File>,
    joints: BufWriter<File>,
}

impl Files {
    fn create(dir: &Path) -> Result<Self> {
        ensure!(
            !dir.join(record::SESSION).exists(),
            "{} is a recording and stays as it is",
            dir.display()
        );
        std::fs::create_dir_all(dir).with_context(|| format!("{}", dir.display()))?;
        let open = |name: &str, head: Vec<String>| -> Result<_> {
            let mut f = BufWriter::new(File::create(dir.join(name))?);
            writeln!(f, "{}", head.join(","))?;
            Ok(f)
        };
        Ok(Self {
            trackers: open(record::TRACKER_POSES, record::tracker_columns())?,
            joints: open("joints.csv", record::joint_columns())?,
        })
    }

    fn write(&mut self, p: &Played, trackers: &str) -> Result<()> {
        self.trackers.write_all(trackers.as_bytes())?;
        let mut l = Line::new(p.frame, p.at);
        let joints: Vec<Option<V3>> = match p.out.place {
            Some(c) => {
                l.add("steamvr");
                let f = c.to_world();
                // From Unity's axes to SteamVR's.
                let f = |p| {
                    let [x, y, z] = f(p);
                    [x, y, -z]
                };
                p.out.joints.iter().map(|j| j.map(f)).collect()
            }
            None => {
                l.add("preview");
                let f = to_preview(None, &p.settings);
                p.out.joints.iter().map(|j| j.map(&f)).collect()
            }
        };
        (0..BODY).for_each(|i| l.maybe(joints.get(i).copied().flatten()));
        self.joints.write_all(l.end().as_bytes())?;
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        self.trackers.flush()?;
        self.joints.flush()?;
        Ok(())
    }
}

/// Compares with the recorded trackers, character by character.
struct Check {
    recorded: Table,
    head: Vec<String>,
    same: usize,
    different: usize,
    first: Option<String>,
    /// Largest distance between two positions, m.
    off: f32,
    /// Frames after the end of the recorded file.
    beyond: usize,
}

impl Check {
    fn open(dir: &Path) -> Result<Self> {
        let head = record::tracker_columns();
        let recorded = Table::open(&dir.join(record::TRACKER_POSES), &head)?;
        ensure!(
            recorded.head == head.join(","),
            "{} has other columns",
            recorded.name
        );
        Ok(Self {
            recorded,
            head,
            same: 0,
            different: 0,
            first: None,
            off: 0.0,
            beyond: 0,
        })
    }

    fn compare(&mut self, line: &str) -> Result<()> {
        let Some(was) = self.recorded.raw()? else {
            self.beyond += 1;
            return Ok(());
        };
        let now = line.trim_end();
        if was == now {
            self.same += 1;
            return Ok(());
        }
        self.different += 1;
        let (was, now) = (split(&was), split(now));
        if self.first.is_none() {
            let i = (0..now.len()).find(|i| was.get(*i) != now.get(*i));
            let i = i.unwrap_or_default();
            let get = |v: &[String]| v.get(i).cloned().unwrap_or_default();
            self.first = Some(format!(
                "frame {} at {} s: {} was {:?} and is {:?}",
                now[0],
                now[1],
                self.head[i],
                get(&was),
                get(&now)
            ));
        }
        let was = was.get(4..).unwrap_or_default();
        for (a, b) in was.chunks(7).zip(now[4..].chunks(7)) {
            let d: Vec<f32> = a
                .iter()
                .zip(b)
                .take(3)
                .map_while(|(a, b)| Some(a.parse::<f32>().ok()? - b.parse::<f32>().ok()?))
                .collect();
            self.off = self.off.max(d.iter().map(|d| d * d).sum::<f32>().sqrt());
        }
        Ok(())
    }

    /// `complete` if the recording has its end, so that no frame may be missing.
    fn finish(mut self, complete: bool) -> Result<()> {
        if let Some(first) = &self.first {
            bail!(
                "{} of {} frames differ, positions by up to {:.1} mm; the first is {first}",
                self.different,
                self.same + self.different,
                self.off * 1e3
            );
        }
        ensure!(
            self.recorded.raw()?.is_none(),
            "trackers of frames that are not there"
        );
        ensure!(
            self.beyond == 0 || !complete,
            "the trackers of the last {} frames are missing",
            self.beyond
        );
        ensure!(self.same > 0, "nothing to compare");
        eprintln!("the trackers of all {} frames are the same", self.same);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{Disk, Recorder};
    use crate::testrun::{long_ago, setup, shots, Plan, PATIENT};
    use crate::web::Settings;
    use std::process::{Command, Stdio};

    /// A folder for one test, gone when it ends.
    struct Temp(PathBuf);

    impl Temp {
        fn new(name: &str) -> Self {
            let p = std::env::temp_dir().join(format!("fbt-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Everything that can happen in a run.
    fn eventful() -> Plan {
        Plan {
            secs: 60.0,
            away: [5.0, 5.7],
            arms_out: [8.0, 10.0],
            settings: 11.0,
            taken_off: [12.0, 13.5],
            realign: 15.0,
            silent: [36.0, 42.0],
            unplugged: [46.0, 52.0],
            lens: 56.0,
        }
    }

    /// Does what the live program does with its frames, and rests after each.
    fn record(dir: &Path, plan: &Plan, rest: Duration) -> Vec<Output> {
        let disk = Disk::start();
        let start = Start {
            setup: setup(),
            settings: Settings::default(),
            lens: None,
        };
        let (about, t0) = (vec![("memo", "test".to_string())], long_ago());
        let mut tracking = Tracking::new(start.setup);
        let mut recorder = Recorder::new(disk.clone(), dir.into(), about, start, true, t0);
        let mut out = vec![];
        for s in shots(plan, t0) {
            let i = s.input();
            let o = tracking.step(&i);
            recorder.frame(&i, None, &o, s.ready + Duration::from_micros(300));
            out.push(o);
            std::thread::sleep(rest);
        }
        assert!(disk.close("test", PATIENT));
        out
    }

    fn check(recording: &Path) -> Result<()> {
        run(&Args {
            recording: recording.into(),
            check: true,
            ..Default::default()
        })
    }

    #[test]
    fn a_replay_gives_the_recorded_trackers() {
        let t = Temp::new("replay");
        let dir = t.0.join("recording");
        let out = record(&dir, &eventful(), Duration::ZERO);
        // The run has to contain what could go wrong.
        let events = std::fs::read_to_string(dir.join(record::EVENTS)).unwrap();
        for e in [
            "picture_size",
            "settings",
            "lens",
            "realign",
            "driver",
            "new_session",
            "camera_restored",
            "camera_found",
            "end",
        ] {
            assert!(events.contains(&format!(",{e},")), "{e}:\n{events}");
        }
        let poses = |o: &Output| o.trackers.poses.iter().flatten().count();
        assert!(out.iter().any(|o| poses(o) == 0) && out.iter().any(|o| poses(o) == 8));
        assert!(out.iter().any(|o| o.trackers.stand > 0.9));
        assert!(out.iter().any(|o| o.facing.is_none() && poses(o) > 0));
        check(&dir).unwrap();

        // Comparing twice the same nonsense would prove nothing: each part of the recording counts.
        let copy = t.0.join("copy");
        let changed = |file: &str, change: &dyn Fn(Vec<String>) -> Vec<String>| {
            let _ = std::fs::remove_dir_all(&copy);
            std::fs::create_dir(&copy).unwrap();
            for f in std::fs::read_dir(&dir).unwrap().flatten() {
                let text = std::fs::read_to_string(f.path()).unwrap();
                let mut lines: Vec<_> = text.lines().map(String::from).collect();
                if f.file_name() == file || file.is_empty() {
                    lines = change(lines);
                }
                std::fs::write(copy.join(f.file_name()), lines.join("\n") + "\n").unwrap();
            }
            check(&copy).map_err(|e| e.to_string())
        };
        assert!(changed(record::POSES, &|l| l).is_ok());
        // The first recordings do not have this column.
        let older = |l: Vec<String>| {
            let i = split(&l[0]).iter().position(|c| c == "submitted_t_s");
            let without = |l: &String| {
                let mut f = split(l);
                f.remove(i.unwrap());
                f.join(",")
            };
            l.iter().map(without).collect()
        };
        assert!(changed(record::POSES, &older).is_ok());
        let number = |l: &str| l.split(',').next().unwrap().parse::<u64>().ok();
        let renumber = |l: &str, n: u64| format!("{n}{}", &l[l.find(',').unwrap()..]);
        // Packets that count one frame later than they came.
        let late = |l: Vec<String>| {
            let to = |l: &String| number(l).map_or(l.clone(), |n| renumber(l, n + 1));
            l.iter().map(to).collect()
        };
        let e = changed(record::DEVICES, &late).unwrap_err();
        assert!(e.contains("frames differ"), "{e}");
        // Without what somebody did on the web page.
        for what in [record::REALIGN, record::SETTINGS, record::LENS] {
            let without = |mut l: Vec<String>| {
                l.retain(|l| !l.contains(&format!(",{what},")));
                l
            };
            let e = changed(record::EVENTS, &without).unwrap_err();
            assert!(e.contains("frames differ"), "{what}: {e}");
        }
        // Without the frames that show nobody.
        let empty: Vec<u64> = (0..)
            .zip(&out)
            .filter(|(_, o)| o.bbox.is_none())
            .map(|(n, _)| n)
            .collect();
        assert!(empty.len() > 20);
        let gap = |mut l: Vec<String>| {
            l.retain(|l| number(l).is_none_or(|n| !empty.contains(&n)));
            l
        };
        let e = changed(record::POSES, &gap).unwrap_err();
        assert!(e.contains("comes where"), "{e}");
        // The same with new numbers in all files, so that only the poses can tell.
        let closed = |l: Vec<String>| {
            let to = |l: &String| {
                let Some(n) = number(l) else {
                    return l.clone();
                };
                renumber(l, n - empty.iter().filter(|e| **e < n).count() as u64)
            };
            // Packets stay, as the old recordings had it.
            let packets = l[0].contains("hmd_");
            let l = if packets { l } else { gap(l) };
            l.iter().map(to).collect()
        };
        let all = |l: Vec<String>| match l[0].starts_with("frame,") {
            true => closed(l),
            false => l,
        };
        let e = changed("", &all).unwrap_err();
        assert!(e.contains("frames differ"), "{e}");
        // Rounding as the old recordings did.
        let round = |l: Vec<String>| {
            let field = |(i, f): (usize, &str)| match f.parse::<f32>() {
                Ok(v) if i > 6 => format!("{v:.2}"),
                _ => f.to_string(),
            };
            let line = |l: &String| l.split(',').enumerate().map(field).collect::<Vec<_>>();
            l.iter().map(|l| line(l).join(",")).collect()
        };
        let e = changed(record::POSES, &round).unwrap_err();
        assert!(e.contains("frames differ"), "{e}");
    }

    #[test]
    fn a_line_that_was_cut_off_is_left_out() {
        let t = Temp::new("cut");
        let p = t.0.join("a.csv");
        std::fs::write(&p, "b,a\n1,\"x, \"\"y\"\"\nz\"\n2,\n3,ab").unwrap();
        let mut t = Table::open(&p, &["a".into(), "b".into()]).unwrap();
        assert_eq!(t.next().unwrap().unwrap(), ["x, \"y\"\nz", "1"]);
        assert_eq!(t.next().unwrap().unwrap(), ["", "2"]);
        assert!(t.next().unwrap().is_none());
        assert!(Table::open(&p, &["c".into()]).is_err());
        // Inside a letter of three bytes.
        std::fs::write(&p, b"a,b\n1,\xe5\xba\xa7\n2,\xe5\xba").unwrap();
        let mut t = Table::open(&p, &["a".into(), "b".into()]).unwrap();
        assert_eq!(t.next().unwrap().unwrap(), ["1", "座"]);
        assert!(t.next().unwrap().is_none());
    }

    #[test]
    fn a_recording_that_breaks_off_can_be_replayed() {
        let t = Temp::new("killed");
        let dir = t.0.join("recording");
        record(&dir, &Plan::quiet(2.0), Duration::ZERO);
        // As if the program was killed while it wrote.
        for (name, keep) in [
            (record::EVENTS, "\n0,"),
            (record::POSES, "\n70,"),
            (record::TRACKER_POSES, "\n60,"),
        ] {
            let text = std::fs::read_to_string(dir.join(name)).unwrap();
            std::fs::write(dir.join(name), &text[..text.rfind(keep).unwrap() + 9]).unwrap();
        }
        check(&dir).unwrap();
        // With its end, the same is an error.
        let p = dir.join(record::EVENTS);
        let end = std::fs::read_to_string(&p).unwrap();
        let whole = &end[..end.rfind('\n').unwrap() + 1];
        std::fs::write(&p, format!("{whole}80,9.0,end,\n")).unwrap();
        assert!(check(&dir).unwrap_err().to_string().contains("missing"));
    }

    /// Not a test: the child of the next one.
    #[test]
    #[ignore]
    fn child() {
        if let Some(dir) = std::env::var_os("FBT_TEST_RECORDING") {
            let rest = Duration::from_millis(2);
            record(Path::new(&dir), &Plan::quiet(600.0), rest);
        }
    }

    #[test]
    fn a_killed_program_leaves_a_recording_that_can_be_replayed() {
        let t = Temp::new("sigkill");
        let dir = t.0.join("recording");
        let mut c = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "replay::tests::child", "--ignored"])
            .env("FBT_TEST_RECORDING", &dir)
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let files = [record::DEVICES, record::POSES, record::TRACKER_POSES];
        let sizes = || files.map(|n| std::fs::metadata(dir.join(n)).map_or(0, |m| m.len()));
        let wait = |what: &dyn Fn([u64; 3]) -> bool| {
            let asked = Instant::now();
            while !what(sizes()) && asked.elapsed() < PATIENT / 2 {
                std::thread::sleep(Duration::from_micros(200));
            }
            what(sizes())
        };
        // Some frames are written, and it is busy with the next ones.
        let written = wait(&|s| s.iter().all(|n| *n > 20_000));
        let before = sizes();
        let busy = wait(&|s| s != before);
        c.kill().unwrap();
        c.wait().unwrap();
        let events = std::fs::read_to_string(dir.join(record::EVENTS)).unwrap();
        let ended = events.contains(",end,");
        assert!(
            written && busy && !ended,
            "nothing was written while it ran"
        );
        check(&dir).unwrap();
        // Nothing that a frame needs is missing: no file is ahead of the one before it.
        let rows = files.map(|n| {
            let mut t = Table::open(&dir.join(n), &["frame".into(), "t_s".into()]).unwrap();
            while t.next().unwrap().is_some() {}
            t.end().unwrap().0
        });
        assert!(rows[2] > 20 && rows.is_sorted_by(|a, b| a >= b), "{rows:?}");
    }

    #[test]
    fn a_missing_part_does_not_go_unnoticed() {
        let t = Temp::new("uneven");
        let uneven = |dir: &Path| {
            let mut p = Player::open(dir, read_start(dir).unwrap()).unwrap();
            while p.next().unwrap().is_some() {}
            p.uneven().unwrap()
        };
        for (cut, hints) in [
            (None, 0),
            (Some(record::DEVICES), 1),
            (Some(record::TRACKER_POSES), 1),
            // Neither the trackers nor the last line nor the packets fit.
            (Some(record::POSES), 3),
        ] {
            let dir = t.0.join(cut.unwrap_or("whole"));
            record(&dir, &Plan::quiet(5.0), Duration::ZERO);
            if let Some(name) = cut {
                let p = dir.join(name);
                let text = std::fs::read_to_string(&p).unwrap();
                let lines: Vec<_> = text.lines().collect();
                std::fs::write(&p, lines[..lines.len() * 6 / 10].join("\n") + "\n").unwrap();
            }
            let said = uneven(&dir);
            assert!(said.len() == hints, "{cut:?}: {said:?}");
            assert!(said.iter().all(|s| s.contains(cut.unwrap())), "{said:?}");
        }
    }

    #[test]
    fn times_are_exact() {
        let t = |s| time(s).unwrap();
        assert_eq!(t("12.000000345"), Some(Duration::new(12, 345)));
        assert_eq!(
            (t("5.95"), t("")),
            (Some(Duration::from_millis(5950)), None)
        );
        assert!(time("1.0000000001").is_err() && time("-1").is_err() && time("x").is_err());
    }
}
