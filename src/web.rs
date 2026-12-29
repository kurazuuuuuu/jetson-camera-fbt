//! Browser preview, settings and driver download. Plain HTTP/1.1, one thread per connection.
use crate::capture::Frame;
use crate::record::Disk;
use crate::solve::Lens;
use crate::steamvr::peer_allowed;
use anyhow::{Context, Result};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream, UdpSocket};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const PAGE: &str = include_str!("../web/index.html");
const BOARD: &str = include_str!("../web/board.html");
const MAX_CONNECTIONS: usize = 16;
const PREVIEW_WIDTH: usize = 640;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub user_height: f32,
    pub hfov: f32,
    /// Found by calibration and kept for the preview without an HMD.
    pub cam_height: f32,
    pub cam_pitch: f32,
    /// 1 to send elbow trackers. Arms are too fast for them to be good.
    pub elbows: f32,
    /// How far ahead of now trackers are sent, ms, to make up for the time until they are seen.
    pub lead: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            user_height: 1.7,
            hfov: 70.0,
            cam_height: 1.0,
            cam_pitch: 0.0,
            elbows: 0.0,
            lead: 0.0,
        }
    }
}

impl Settings {
    pub fn fields(&mut self) -> [(&'static str, &mut f32, f32, f32); 6] {
        [
            ("user_height", &mut self.user_height, 1.0, 2.3),
            ("hfov", &mut self.hfov, 30.0, 150.0),
            ("cam_height", &mut self.cam_height, 0.0, 3.0),
            ("cam_pitch", &mut self.cam_pitch, -60.0, 60.0),
            ("elbows", &mut self.elbows, 0.0, 1.0),
            ("lead", &mut self.lead, 0.0, 50.0),
        ]
    }

    /// Apply `key=value` pairs, ignoring unknown keys and out-of-range values.
    pub fn apply(&mut self, text: &str) {
        for (k, v) in text.split(['&', '\n']).filter_map(|p| p.split_once('=')) {
            let Ok(v) = v.trim().parse::<f32>() else {
                continue;
            };
            for (name, slot, lo, hi) in self.fields() {
                if name == k.trim() && (lo..=hi).contains(&v) {
                    *slot = v;
                }
            }
        }
    }

    pub fn to_text(mut self) -> String {
        self.fields()
            .map(|(k, v, ..)| format!("{k}={v}"))
            .join("\n")
    }

    pub fn to_json(mut self) -> String {
        format!(
            "{{{}}}",
            self.fields()
                .map(|(k, v, ..)| format!("\"{k}\":{v}"))
                .join(",")
        )
    }
}

#[derive(Default)]
struct Latest {
    seq: u64,
    frame: Option<Arc<Frame>>,
    state: Arc<String>,
}

pub struct Shared {
    latest: Mutex<Latest>,
    changed: Condvar,
    video_viewers: AtomicUsize,
    connections: AtomicUsize,
    pub realign: AtomicBool,
    pub settings: Mutex<Settings>,
    settings_path: PathBuf,
    driver_zip: PathBuf,
    lan: bool,
    pub lens: Mutex<Option<Lens>>,
    lens_path: PathBuf,
    calibrator: PathBuf,
    calibrating: AtomicBool,
    /// Last status line of the calibrator, JSON.
    calibration: Mutex<String>,
    disk: Disk,
}

impl Shared {
    pub fn new(
        settings: Settings,
        settings_path: PathBuf,
        driver_zip: PathBuf,
        calibrator: PathBuf,
        lan: bool,
        disk: Disk,
    ) -> Self {
        let lens_path = settings_path.with_file_name("lens.conf");
        Self {
            latest: Mutex::default(),
            changed: Condvar::new(),
            video_viewers: AtomicUsize::new(0),
            connections: AtomicUsize::new(0),
            realign: AtomicBool::new(false),
            settings: Mutex::new(settings),
            settings_path,
            driver_zip,
            lan,
            lens: Mutex::new(load_lens(&lens_path)),
            lens_path,
            calibrator,
            calibrating: AtomicBool::new(false),
            calibration: Mutex::new("{}".into()),
            disk,
        }
    }

    /// Publish a processed frame. The image is kept only while someone is watching.
    pub fn publish(&self, frame: Option<Frame>, state: String) {
        let frame = frame
            .filter(|_| self.video_viewers.load(Relaxed) > 0)
            .map(Arc::new);
        let mut l = self.latest.lock().unwrap();
        l.seq += 1;
        l.frame = frame;
        l.state = Arc::new(state);
        drop(l);
        self.changed.notify_all();
    }

    fn wait(&self, seen: u64) -> (u64, Option<Arc<Frame>>, Arc<String>) {
        let l = self.latest.lock().unwrap();
        let (l, _) = self
            .changed
            .wait_timeout_while(l, Duration::from_secs(2), |l| l.seq == seen)
            .unwrap();
        (l.seq, l.frame.clone(), l.state.clone())
    }
}

impl Shared {
    /// Remember where the camera stands, if that changed noticeably.
    pub fn store_camera(&self, height: f32, pitch: f32) {
        let now = {
            let mut c = self.settings.lock().unwrap();
            if (c.cam_height - height).abs() < 0.02 && (c.cam_pitch - pitch).abs() < 0.5 {
                return;
            }
            c.apply(&format!("cam_height={height:.2}&cam_pitch={pitch:.1}"));
            *c
        };
        self.save(now);
    }

    /// Version of the driver offered for download, written by driver/build.sh next to the zip.
    fn driver_version(&self) -> String {
        std::fs::read_to_string(self.driver_zip.with_extension("version"))
            .ok()
            .and_then(|t| t.split_whitespace().next().map(str::to_string))
            .filter(|v| v.bytes().all(|b| b.is_ascii_digit() || b == b'.'))
            .unwrap_or_default()
    }

    fn save(&self, s: Settings) {
        self.disk.save(&self.settings_path, s.to_text());
    }
}

fn load_lens(path: &std::path::Path) -> Option<Lens> {
    Lens::parse(&std::fs::read_to_string(path).ok()?)
}

/// Runs the calibrator, which fetches snapshots from this server over loopback.
fn calibrate(sh: Arc<Shared>, port: u16) {
    if sh.calibrating.swap(true, Relaxed) {
        return;
    }
    std::thread::spawn(move || {
        *sh.calibration.lock().unwrap() = r#"{"state":"collecting","msg":"準備しています"}"#.into();
        let run = || -> std::io::Result<bool> {
            let mut child = std::process::Command::new("python3")
                .arg(&sh.calibrator)
                .arg(format!("http://127.0.0.1:{port}/snapshot.jpg"))
                .arg(&sh.lens_path)
                .stdout(std::process::Stdio::piped())
                .spawn()?;
            let out = child.stdout.take().expect("stdout is piped");
            for l in BufReader::new(out).lines() {
                *sh.calibration.lock().unwrap() = l?;
            }
            Ok(child.wait()?.success())
        };
        let r = run();
        if !matches!(r, Ok(true)) {
            eprintln!("calibrator: {r:?}");
            *sh.calibration.lock().unwrap() =
                r#"{"state":"failed","msg":"校正プログラムが動きませんでした"}"#.into();
        }
        *sh.lens.lock().unwrap() = load_lens(&sh.lens_path);
        // Geometry changed, so the SteamVR alignment has to be redone.
        sh.realign.store(true, Relaxed);
        sh.calibrating.store(false, Relaxed);
    });
}

pub fn spawn(addr: &str, shared: Arc<Shared>) -> Result<()> {
    let listener = TcpListener::bind(addr).with_context(|| format!("web server on {addr}"))?;
    std::thread::spawn(move || {
        for s in listener.incoming().flatten() {
            let ok = s
                .peer_addr()
                .is_ok_and(|a| peer_allowed(a.ip(), shared.lan));
            if !ok || shared.connections.load(Relaxed) >= MAX_CONNECTIONS {
                continue;
            }
            shared.connections.fetch_add(1, Relaxed);
            let sh = shared.clone();
            std::thread::spawn(move || {
                let _ = handle(s, &sh);
                sh.connections.fetch_sub(1, Relaxed);
            });
        }
    });
    Ok(())
}

/// Addresses at which the PC can reach us: the USB cable, the one this download came through,
/// and with --lan the one on the default network.
fn driver_hosts(used: IpAddr, lan: bool) -> String {
    let route = || {
        // Connecting a UDP socket only picks the local address; nothing is sent.
        let s = UdpSocket::bind("0.0.0.0:0").ok()?;
        s.connect("192.0.2.1:9").ok()?;
        Some(s.local_addr().ok()?.ip())
    };
    let mut v = vec![IpAddr::from([192, 168, 55, 1])];
    for ip in [Some(used.to_canonical()), lan.then(route).flatten()]
        .into_iter()
        .flatten()
    {
        if ip.is_ipv4() && !ip.is_loopback() && !v.contains(&ip) {
            v.push(ip);
        }
    }
    v.iter()
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn find(b: &[u8], what: &[u8], from: usize) -> Option<usize> {
    let n = b.get(from..)?.windows(what.len()).position(|w| w == what)?;
    Some(from + n)
}

fn crc32(b: &[u8]) -> u32 {
    !b.iter().fold(!0, |mut c: u32, &v| {
        c ^= v as u32;
        for _ in 0..8 {
            c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
        }
        c
    })
}

/// Writes the addresses into the driver's settings inside the zip. driver/build.sh stores that
/// file uncompressed and padded, so its size stays the same and only the checksum changes.
/// The zip is returned untouched if it does not look as expected.
fn set_driver_hosts(mut zip: Vec<u8>, version: &str, hosts: &str) -> Vec<u8> {
    let path = format!("fbt-driver-{version}/fbt/resources/settings/default.vrsettings");
    let patch = |z: &mut Vec<u8>| -> Option<()> {
        let path = path.as_bytes();
        const KEY: &[u8] = b"\"host\": ";
        let name = find(z, path, 0)?;
        let local = name.checked_sub(30)?;
        let central = find(z, path, name + path.len())?.checked_sub(46)?;
        let stored = z[local..].starts_with(b"PK\x03\x04") && z[local + 8..local + 10] == [0, 0];
        if !stored || !z[central..].starts_with(b"PK\x01\x02") {
            return None;
        }
        let u = |i: usize| u32::from_le_bytes(std::array::from_fn(|k| z[i + k])) as usize;
        let data = name + path.len() + u16::from_le_bytes([z[local + 28], z[local + 29]]) as usize;
        let end = data + u(local + 18);
        let at = find(z.get(..end)?, KEY, data)? + KEY.len();
        let room = find(&z[..end], b"\n", at)? - at;
        let value = format!("{:<room$}", format!("\"{hosts}\""));
        if value.len() != room {
            return None;
        }
        z[at..at + room].copy_from_slice(value.as_bytes());
        let crc = crc32(&z[data..end]).to_le_bytes();
        z[local + 14..local + 18].copy_from_slice(&crc);
        z[central + 16..central + 20].copy_from_slice(&crc);
        Some(())
    };
    if patch(&mut zip).is_none() {
        eprintln!("driver zip has an unexpected layout; it will only work over USB");
    }
    zip
}

fn respond(
    s: &mut TcpStream,
    status: &str,
    ctype: &str,
    extra: &str,
    body: &[u8],
) -> std::io::Result<()> {
    write!(
        s,
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\n{extra}Connection: close\r\n\r\n",
        body.len()
    )?;
    s.write_all(body)
}

fn handle(mut s: TcpStream, sh: &Arc<Shared>) -> std::io::Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(5)))?;
    s.set_write_timeout(Some(Duration::from_secs(5)))?;
    s.set_nodelay(true)?;
    let mut r = BufReader::new(s.try_clone()?.take(16 * 1024));
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut it = line.split_whitespace();
    let (method, path) = (
        it.next().unwrap_or("").to_string(),
        it.next().unwrap_or("").to_string(),
    );
    let (mut len, mut from_page) = (0usize, false);
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            match k.to_ascii_lowercase().as_str() {
                "content-length" => len = v.trim().parse().unwrap_or(0),
                // Browsers cannot send this cross-site without a CORS preflight, which we refuse.
                "x-fbt" => from_page = true,
                _ => {}
            }
        }
    }
    const TEXT: &str = "text/plain; charset=utf-8";
    match (method.as_str(), path.as_str()) {
        ("GET", "/") => respond(
            &mut s,
            "200 OK",
            "text/html; charset=utf-8",
            "",
            PAGE.as_bytes(),
        ),
        ("GET", "/board") => respond(
            &mut s,
            "200 OK",
            "text/html; charset=utf-8",
            "",
            BOARD.as_bytes(),
        ),
        ("GET", "/snapshot.jpg") => {
            sh.video_viewers.fetch_add(1, Relaxed);
            let mut seen = sh.latest.lock().unwrap().seq;
            let mut found = None;
            for _ in 0..5 {
                let (seq, frame, _) = sh.wait(seen);
                seen = seq;
                found = frame;
                if found.is_some() {
                    break;
                }
            }
            sh.video_viewers.fetch_sub(1, Relaxed);
            match found {
                Some(f) => {
                    let jpg = encode(&f, f.w, 95)?;
                    respond(&mut s, "200 OK", "image/jpeg", "", &jpg)
                }
                None => respond(&mut s, "503 Service Unavailable", TEXT, "", b"no frame"),
            }
        }
        ("GET", "/calibration") => {
            let st = sh.calibration.lock().unwrap().clone();
            let lens = sh.lens.lock().unwrap().is_some();
            respond(
                &mut s,
                "200 OK",
                "application/json",
                "",
                format!("{{\"lens\":{lens},\"status\":{st}}}").as_bytes(),
            )
        }
        ("GET", "/frames") => {
            sh.video_viewers.fetch_add(1, Relaxed);
            let r = frames(s, sh);
            sh.video_viewers.fetch_sub(1, Relaxed);
            r
        }
        ("GET", "/fbt-driver.zip") => match std::fs::read(&sh.driver_zip) {
            Ok(b) => {
                let hosts = driver_hosts(s.local_addr()?.ip(), sh.lan);
                let version = sh.driver_version();
                let b = set_driver_hosts(b, &version, &hosts);
                respond(
                    &mut s,
                    "200 OK",
                    "application/zip",
                    &format!("Content-Disposition: attachment; filename=\"fbt-driver-{version}.zip\"\r\n"),
                    &b,
                )
            }
            Err(_) => respond(
                &mut s,
                "404 Not Found",
                TEXT,
                "",
                b"driver not built: run driver/build.sh",
            ),
        },
        ("GET", "/settings") => {
            let j = sh.settings.lock().unwrap().to_json();
            respond(&mut s, "200 OK", "application/json", "", j.as_bytes())
        }
        ("GET", "/driver-version") => {
            respond(&mut s, "200 OK", TEXT, "", sh.driver_version().as_bytes())
        }
        ("POST", _) if !from_page => respond(&mut s, "403 Forbidden", TEXT, "", b""),
        ("POST", "/calibrate") => {
            calibrate(sh.clone(), s.local_addr()?.port());
            respond(&mut s, "204 No Content", TEXT, "", b"")
        }
        ("POST", "/realign") => {
            sh.realign.store(true, Relaxed);
            respond(&mut s, "204 No Content", TEXT, "", b"")
        }
        ("POST", "/settings") => {
            let mut body = vec![0; len.min(1024)];
            r.read_exact(&mut body)?;
            let now = {
                let mut c = sh.settings.lock().unwrap();
                c.apply(&String::from_utf8_lossy(&body));
                *c
            };
            sh.save(now);
            respond(
                &mut s,
                "200 OK",
                "application/json",
                "",
                now.to_json().as_bytes(),
            )
        }
        _ => respond(&mut s, "404 Not Found", TEXT, "", b"not found"),
    }
}

/// Endless sequence of [u32 json length][json][u32 jpeg length][jpeg], little endian.
/// Image and overlay travel together so that the skeleton never leads the picture.
fn frames(mut s: TcpStream, sh: &Shared) -> std::io::Result<()> {
    write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n")?;
    let mut seen = 0;
    loop {
        let (seq, frame, state) = sh.wait(seen);
        // While idle, empty records keep the connection checked.
        let (json, jpg) = if seq == seen {
            (String::new(), vec![])
        } else {
            let jpg = frame.map(|f| encode(&f, PREVIEW_WIDTH, 70)).transpose()?;
            (state.to_string(), jpg.unwrap_or_default())
        };
        seen = seq;
        let mut m = Vec::with_capacity(8 + json.len() + jpg.len());
        for part in [json.as_bytes(), &jpg] {
            m.extend_from_slice(&(part.len() as u32).to_le_bytes());
            m.extend_from_slice(part);
        }
        s.write_all(&m)?;
    }
}

fn encode(f: &Frame, width: usize, quality: u8) -> std::io::Result<Vec<u8>> {
    let k = f.w.div_ceil(width).max(1);
    let (w, h) = (f.w / k, f.h / k);
    let mut px = Vec::with_capacity(w * h * 4);
    f.with_pixels(|data| {
        for y in 0..h {
            for x in 0..w {
                let o = (y * k * f.w + x * k) * 4;
                px.extend_from_slice(&data[o..o + 4]);
            }
        }
    })
    .map_err(std::io::Error::other)?;
    let mut out = vec![];
    jpeg_encoder::Encoder::new(&mut out, quality)
        .encode(&px, w as u16, h as u16, jpeg_encoder::ColorType::Bgra)
        .map_err(std::io::Error::other)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_and_unknown_zip() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(
            set_driver_hosts(b"PK junk".to_vec(), "1.0.0", "1.2.3.4"),
            b"PK junk"
        );
    }

    #[test]
    fn settings_reject_bad_values() {
        let mut s = Settings::default();
        s.apply("user_height=1.62&hfov=999&cam_pitch=NaN&bogus=1");
        assert_eq!((s.user_height, s.hfov, s.cam_pitch), (1.62, 70.0, 0.0));
        let mut t = Settings {
            user_height: 2.0,
            ..s
        };
        t.apply(&s.to_text());
        assert_eq!(t.user_height, 1.62);
    }
}
