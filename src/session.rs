//! What one start of the program used: `session.conf` of a recording, and the name of its folder.
use crate::calib::CamPose;
use crate::shape::Shape;
use crate::solve::Lens;
use crate::tracking::{Setup, Tuning};
use crate::web::Settings;
use anyhow::{bail, Result};
use std::time::{SystemTime, UNIX_EPOCH};

/// Raised when an older `fbt replay` would misread a recording.
const FORMAT: &str = "1";
/// Commit and hash of `src/`, from build.rs.
pub const PROGRAM: [(&str, &str); 2] = [
    ("commit", env!("FBT_COMMIT")),
    ("source", env!("FBT_SOURCE")),
];
/// Keys that tell a reader where a recording comes from. They change nothing in a replay.
const ABOUT: [&str; 21] = [
    "started",
    "memo",
    "previous",
    "restart_reason",
    "commit",
    "source",
    "network",
    "network_bytes",
    "network_date",
    "detector",
    "detector_bytes",
    "detector_date",
    "input",
    "mode",
    "slots",
    "jpeg",
    "rate",
    // Written by tools/convert_recording.py.
    "converted_from",
    "estimated",
    "unknown",
    "limits",
];

/// Everything the solver starts with.
#[derive(Clone, Copy, Debug)]
pub struct Start {
    pub setup: Setup,
    pub settings: Settings,
    pub lens: Option<Lens>,
}

impl Start {
    /// `about` comes first, with the keys in ABOUT.
    pub fn to_text(mut self, about: &[(&str, String)]) -> String {
        let mut out = format!("format={FORMAT}\n");
        let mut line = |k: &str, v: String| {
            // A line break in a value would end the line.
            out += &format!("{k}={}\n", v.replace(['\n', '\r'], " ").trim());
        };
        for (k, v) in about {
            line(k, v.clone());
        }
        for (k, v) in self.setup.tuning.fields() {
            line(k, v.to_string());
        }
        for (k, v, ..) in self.settings.fields() {
            line(k, v.to_string());
        }
        line("lens", self.lens.map_or(String::new(), Lens::to_text));
        let camera = self.setup.camera.map(CamPose::to_text);
        line("camera", camera.unwrap_or_default());
        for (k, v) in self.setup.shape.values() {
            line(&format!("body.{k}"), v.to_string());
        }
        out
    }

    /// Reads `to_text`. Recordings of other versions have keys that this one does not know, or lack
    /// some; both are only worth a warning, which is what the second value holds.
    pub fn parse(text: &str) -> Result<(Self, Vec<String>)> {
        let mut s = Self {
            setup: Setup {
                tuning: Tuning::default(),
                shape: Shape::default(),
                camera: None,
            },
            settings: Settings::default(),
            lens: None,
        };
        let mut missing: Vec<String> = s.to_text(&[]).lines().filter_map(key).collect();
        let mut warnings = vec![];
        for l in text.lines().filter(|l| !l.trim().is_empty()) {
            let Some((k, v)) = l.split_once('=') else {
                bail!("not key=value: {l}");
            };
            missing.retain(|m| m != k);
            let mut tuning = s.setup.tuning.fields();
            let mut settings = s.settings.fields();
            let number = match k.strip_prefix("body.") {
                Some(k) => s.setup.shape.field(k),
                None => tuning
                    .iter_mut()
                    .map(|(n, v)| (*n, &mut **v))
                    .chain(settings.iter_mut().map(|(n, v, ..)| (*n, &mut **v)))
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| v),
            };
            match (k, number) {
                (_, Some(slot)) => match v.parse() {
                    Ok(v) => *slot = v,
                    Err(_) => bail!("not a number: {l}"),
                },
                ("format", _) if v == FORMAT => {}
                ("format", _) => bail!("format {v}, but this program reads {FORMAT}"),
                ("lens" | "camera", _) if v.is_empty() => {}
                ("lens", _) => match Lens::parse(v) {
                    Some(l) => s.lens = Some(l),
                    None => bail!("not a lens: {l}"),
                },
                ("camera", _) => match CamPose::parse(v) {
                    Some(c) => s.setup.camera = Some(c),
                    None => bail!("not a camera: {l}"),
                },
                (k, _) if ABOUT.contains(&k) => {}
                (k, _) => warnings.push(format!("{k} is unknown to this program and ignored")),
            }
        }
        for k in missing {
            warnings.push(format!("{k} is missing; using the default"));
        }
        Ok((s, warnings))
    }
}

fn key(line: &str) -> Option<String> {
    Some(line.split_once('=')?.0.into())
}

/// Accepts what can be part of a folder's name without surprises.
pub fn memo(s: &str) -> Result<String, String> {
    let fine = |c: char| c.is_alphanumeric() || "-_.".contains(c);
    if !s.chars().all(fine) || s.len() > 200 {
        return Err("only letters, digits, - _ and . in the memo of a recording; its place is always recordings/ next to the settings".into());
    }
    Ok(s.into())
}

/// Of the folder for a recording that starts now.
pub fn name(memo: &str) -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let now = format(now.map_or(0, |d| d.as_secs() as i64), "%Y-%m-%d_%H%M%S");
    match memo {
        "" => now,
        m => format!("{now}_{m}"),
    }
}

/// As 2026-01-31T09:30:00.123+09:00.
pub fn date(t: SystemTime) -> String {
    let t = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let (ms, unix) = (t.subsec_millis(), t.as_secs() as i64);
    let zone = format(unix, "%z");
    let (h, m) = zone.split_at(zone.len().min(3));
    format!("{}.{ms:03}{h}:{m}", format(unix, "%Y-%m-%dT%H:%M:%S"))
}

/// Local time, which the standard library does not know.
fn format(unix: i64, pattern: &str) -> String {
    /// `struct tm`, with room to spare.
    #[repr(C, align(8))]
    struct Tm([u8; 128]);
    extern "C" {
        fn localtime_r(t: *const i64, tm: *mut Tm) -> *mut Tm;
        fn strftime(out: *mut u8, max: usize, pattern: *const u8, tm: *const Tm) -> usize;
    }
    let (mut tm, mut out) = (Tm([0; 128]), [0u8; 64]);
    let pattern = format!("{pattern}\0");
    // SAFETY: all pointers are to live buffers of at least the size that the functions expect.
    let n = unsafe {
        if localtime_r(&unix, &mut tm).is_null() {
            return String::new();
        }
        strftime(out.as_mut_ptr(), out.len(), pattern.as_ptr(), &tm)
    };
    String::from_utf8_lossy(&out[..n]).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_start_is_read_as_it_was_written() {
        let mut s = Start {
            setup: crate::testrun::setup(),
            settings: Settings::default(),
            lens: Lens::parse("1280 720 700.123 701 639.9 361 0.1 -0.02 0.003 0"),
        };
        s.setup.tuning.thr = 0.1 + 0.2;
        s.setup.shape.thigh = 0.123_456_79;
        s.settings.user_height = 1.0 / 0.6;
        let about: Vec<_> = ABOUT.iter().map(|k| (*k, "a=b\nc".to_string())).collect();
        let text = s.to_text(&about);
        let (read, warnings) = Start::parse(&text).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(read.to_text(&about), text);
        assert!(text.contains("\nmemo=a=b c\n") && text.contains("\nbody.thigh=0.12345679\n"));

        // Another version knew one more and one less.
        let other = text.replace("body.thigh=", "body.tail=");
        let (read, warnings) = Start::parse(&other).unwrap();
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert_eq!(read.setup.shape.thigh, Shape::default().thigh);
        for bad in ["format=99", "thr=x", "lens=1 2", "camera=1 2", "thr"] {
            assert!(Start::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn names_of_folders() {
        assert!(memo("座った姿勢-2_a.b").is_ok() && memo("").is_ok());
        for bad in ["/tmp/rec.txt", "a b", "..\\a", "a\nb"] {
            assert!(memo(bad).is_err(), "{bad}");
        }
        assert_eq!(name("").len(), "2026-01-31_093000".len());
        assert!(name("a").ends_with("_a"));
        let d = date(UNIX_EPOCH + std::time::Duration::from_millis(86_400_007));
        assert_eq!(d.len(), "2026-01-31T09:30:00.123+09:00".len(), "{d}");
        assert!(d.starts_with("1970-01-0") && d.contains(".007"), "{d}");
    }
}
