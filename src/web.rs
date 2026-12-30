//! Browser preview, settings and driver download. One thread serves all pages.
use crate::capture::Frame;
use crate::record::Disk;
use crate::solve::Lens;
use crate::steamvr::peer_allowed;
use anyhow::{Context, Result};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Extension, Request, State as Of};
use axum::http::{header, uri::Authority, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::{from_fn, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::service::TowerToHyperService;
use serde::Serialize;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::net::{IpAddr, SocketAddr, UdpSocket};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};
use tokio::task::spawn_blocking;
use tokio::time::{sleep, sleep_until, timeout, Instant};

const PAGE: &str = include_str!("../web/index.html");
const BOARD: &str = include_str!("../web/board.html");
const MSGPACK: &str = include_str!("../web/msgpack.min.js");
const JS: &str = "text/javascript; charset=utf-8";
const MAX_CONNECTIONS: usize = 16;
/// Time between two pictures for a page.
const PERIOD: Duration = Duration::from_millis(33);
/// Bytes that may wait in the kernel for one page. More would be old pictures on a slow line.
const SEND_BUFFER: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Settings {
    pub user_height: f32,
    pub hfov: f32,
    /// Found by calibration and kept for the preview without an HMD.
    pub cam_height: f32,
    pub cam_pitch: f32,
    /// 1 to send elbow trackers. Arms are too fast for them to be good.
    pub elbows: f32,
    /// Degrees clockwise that make the picture upright: 0, or 90 or 270 for a camera on its side.
    pub turn: f32,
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
            turn: 0.0,
            lead: 0.0,
        }
    }
}

impl Settings {
    pub fn fields(&mut self) -> [(&'static str, &mut f32, f32, f32); 7] {
        [
            ("user_height", &mut self.user_height, 1.0, 2.3),
            ("hfov", &mut self.hfov, 30.0, 150.0),
            ("cam_height", &mut self.cam_height, 0.0, 3.0),
            ("cam_pitch", &mut self.cam_pitch, -60.0, 60.0),
            ("elbows", &mut self.elbows, 0.0, 1.0),
            ("turn", &mut self.turn, 0.0, 270.0),
            ("lead", &mut self.lead, 0.0, 50.0),
        ]
    }

    /// Ignores unknown names and values out of range.
    fn set(&mut self, name: &str, value: f32) {
        for (k, slot, lo, hi) in self.fields() {
            if k == name && (lo..=hi).contains(&value) {
                *slot = value;
            }
        }
    }

    /// Applies `key=value` pairs.
    pub fn apply(&mut self, text: &str) {
        for (k, v) in text.split(['&', '\n']).filter_map(|p| p.split_once('=')) {
            if let Ok(v) = v.trim().parse() {
                self.set(k.trim(), v);
            }
        }
    }

    pub fn to_text(mut self) -> String {
        self.fields()
            .map(|(k, v, ..)| format!("{k}={v}"))
            .join("\n")
    }
}

/// What the page shows besides the picture.
#[derive(Default, Serialize)]
pub struct State {
    pub error: Option<&'static str>,
    /// Size of the upright picture, and the degrees clockwise that make the JPEG so.
    pub w: usize,
    pub h: usize,
    pub turn: u16,
    pub fps: f32,
    pub ms: f32,
    pub age_ms: f32,
    pub driver: bool,
    pub driver_version: String,
    pub hmd: bool,
    pub aligned: bool,
    pub progress: f32,
    pub residual_mm: f32,
    pub lag_ms: f32,
    pub hmd_gap_ms: f32,
    pub eyes: bool,
    /// u, v and score of each keypoint in the picture.
    pub points: Vec<[f32; 3]>,
    /// The same joints in the room, m.
    pub joints: Vec<Option<[f32; 3]>>,
}

/// One WebSocket message. Picture and state travel together, so that the skeleton never leads.
#[derive(Serialize)]
struct Packet<'a> {
    state: &'a State,
    #[serde(with = "serde_bytes")]
    jpeg: Option<&'a [u8]>,
}

enum Picture {
    /// As the camera sent it.
    Jpeg(Vec<u8>),
    /// Only this case keeps the frame, so that its buffers are free again soon.
    Pixels(Frame),
}

struct Update {
    state: State,
    picture: Option<Picture>,
}

type Latest = Option<Arc<Update>>;

pub struct Shared {
    latest: watch::Sender<Latest>,
    pub realign: AtomicBool,
    pub settings: Mutex<Settings>,
    settings_path: PathBuf,
    driver_zip: PathBuf,
    lan: bool,
    pub lens: Mutex<Option<Lens>>,
    lens_path: PathBuf,
    calibrator: PathBuf,
    calibrating: AtomicBool,
    /// Last status of the calibrator.
    calibration: Mutex<Value>,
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
            latest: watch::Sender::new(None),
            realign: AtomicBool::new(false),
            settings: Mutex::new(settings),
            settings_path,
            driver_zip,
            lan,
            lens: Mutex::new(load_lens(&lens_path)),
            lens_path,
            calibrator,
            calibrating: AtomicBool::new(false),
            calibration: Mutex::new(json!({})),
            disk,
        }
    }

    /// Publish a processed frame, without ever waiting for a page. The picture is kept only while
    /// someone is watching.
    pub fn publish(&self, frame: Option<Frame>, state: State) {
        let picture = frame
            .filter(|_| self.latest.receiver_count() > 0)
            .map(|mut f| {
                f.jpeg
                    .take()
                    .map_or_else(|| Picture::Pixels(f), Picture::Jpeg)
            });
        self.latest
            .send_replace(Some(Arc::new(Update { state, picture })));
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
        *sh.calibration.lock().unwrap() = json!({"state": "collecting", "msg": "準備しています"});
        let run = || -> std::io::Result<bool> {
            let mut child = std::process::Command::new("python3")
                .arg(&sh.calibrator)
                .arg(format!("http://127.0.0.1:{port}/snapshot.jpg"))
                .arg(&sh.lens_path)
                .stdout(std::process::Stdio::piped())
                .spawn()?;
            let out = child.stdout.take().expect("stdout is piped");
            for l in BufReader::new(out).lines() {
                if let Ok(status) = serde_json::from_str(&l?) {
                    *sh.calibration.lock().unwrap() = status;
                }
            }
            Ok(child.wait()?.success())
        };
        let r = run();
        if !matches!(r, Ok(true)) {
            eprintln!("calibrator: {r:?}");
            *sh.calibration.lock().unwrap() =
                json!({"state": "failed", "msg": "校正プログラムが動きませんでした"});
        }
        *sh.lens.lock().unwrap() = load_lens(&sh.lens_path);
        // Geometry changed, so the SteamVR alignment has to be redone.
        sh.realign.store(true, Relaxed);
        sh.calibrating.store(false, Relaxed);
    });
}

pub fn spawn(addr: &str, shared: Arc<Shared>) -> Result<()> {
    let start = || -> std::io::Result<_> {
        let listener = std::net::TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        // Accepted connections inherit it.
        socket2::SockRef::from(&listener).set_send_buffer_size(SEND_BUFFER)?;
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        Ok((listener, rt))
    };
    let (listener, rt) = start().with_context(|| format!("web server on {addr}"))?;
    std::thread::spawn(move || {
        if let Err(e) = rt.block_on(serve(listener, shared)) {
            eprintln!("web server: {e}");
        }
    });
    Ok(())
}

/// The connection a request came through. Counts as open until the last clone is gone.
#[derive(Clone)]
struct Connection {
    local: SocketAddr,
    _slot: Arc<OwnedSemaphorePermit>,
}

async fn serve(listener: std::net::TcpListener, shared: Arc<Shared>) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::from_std(listener)?;
    let slots = Arc::new(Semaphore::new(MAX_CONNECTIONS));
    let pages = Router::new()
        .route("/", get(Html(PAGE)))
        .route("/board", get(Html(BOARD)))
        .route("/msgpack.js", get(([(header::CONTENT_TYPE, JS)], MSGPACK)))
        .route("/frames", get(frames))
        .route("/snapshot.jpg", get(snapshot))
        .route("/settings", get(settings).post(change_settings))
        .route("/calibration", get(calibration))
        .route("/calibrate", post(start_calibration))
        .route("/realign", post(realign))
        .route("/driver-version", get(driver_version))
        .route("/fbt-driver.zip", get(driver))
        .layer(from_fn(guard))
        .with_state(shared.clone());
    loop {
        let Ok((stream, peer)) = listener.accept().await else {
            // Out of file descriptors, for example.
            sleep(Duration::from_millis(100)).await;
            continue;
        };
        if !peer_allowed(peer.ip(), shared.lan) {
            continue;
        }
        let (Ok(slot), Ok(local), Ok(())) = (
            slots.clone().try_acquire_owned(),
            stream.local_addr(),
            stream.set_nodelay(true),
        ) else {
            continue;
        };
        let connection = Connection {
            local,
            _slot: Arc::new(slot),
        };
        let service = TowerToHyperService::new(pages.clone().layer(Extension(connection)));
        tokio::spawn(async move {
            let serving = hyper::server::conn::http1::Builder::new()
                .timer(TokioTimer::new())
                .header_read_timeout(Duration::from_secs(5))
                .keep_alive(false)
                .serve_connection(TokioIo::new(stream), service)
                .with_upgrades();
            // Ends at once for a WebSocket, which then has its own limits.
            let _ = timeout(Duration::from_secs(15), serving).await;
        });
    }
}

/// Checks every request.
async fn guard(request: Request, next: Next) -> Response {
    let h = request.headers();
    // Browsers cannot send X-Fbt cross-site without a CORS preflight, which we refuse.
    let from_page = request.method() != Method::POST || h.contains_key("x-fbt");
    if !text(h, header::HOST).is_some_and(own_name) {
        let msg = "この名前では開けません。JetsonのIPアドレスで開いてください。";
        return (StatusCode::FORBIDDEN, msg).into_response();
    }
    if !from_page {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut r = next.run(request).await;
    r.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    r
}

fn text(h: &HeaderMap, name: header::HeaderName) -> Option<&str> {
    h.get(name)?.to_str().ok()
}

/// Whether nobody on the internet can own this host name. A page elsewhere could otherwise have
/// its own name point here and pass for ours (DNS rebinding).
fn own_name(host: &str) -> bool {
    host.parse::<Authority>().is_ok_and(|a| {
        let name = a.host().trim_matches(['[', ']']);
        name.parse::<IpAddr>().is_ok() || !name.contains('.') || name.ends_with(".local")
    })
}

/// WebSockets are not bound to one site by the browser, so the page that asks is checked here.
fn own_page(h: &HeaderMap) -> bool {
    text(h, header::ORIGIN)
        .and_then(|o| o.strip_prefix("http://"))
        .is_some_and(|o| Some(o) == text(h, header::HOST))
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

async fn snapshot(Of(sh): Of<Arc<Shared>>) -> Response {
    let mut rx = sh.latest.subscribe();
    let next = async {
        // Pictures are kept from now on; the first update may still be without one.
        while rx.changed().await.is_ok() {
            let u = rx.borrow_and_update().clone();
            if let Some(p) = jpeg(&u, usize::MAX, 95).await {
                return Some(p.into_owned());
            }
        }
        None
    };
    match timeout(Duration::from_secs(4), next).await {
        Ok(Some(p)) => ([(header::CONTENT_TYPE, "image/jpeg")], p).into_response(),
        _ => (StatusCode::SERVICE_UNAVAILABLE, "no frame").into_response(),
    }
}

async fn settings(Of(sh): Of<Arc<Shared>>) -> Json<Settings> {
    Json(*sh.settings.lock().unwrap())
}

async fn change_settings(
    Of(sh): Of<Arc<Shared>>,
    Json(new): Json<HashMap<String, f32>>,
) -> Json<Settings> {
    let now = {
        let mut c = sh.settings.lock().unwrap();
        for (k, v) in new {
            c.set(&k, v);
        }
        *c
    };
    sh.save(now);
    Json(now)
}

async fn calibration(Of(sh): Of<Arc<Shared>>) -> Json<Value> {
    let lens = sh.lens.lock().unwrap().is_some();
    Json(json!({"lens": lens, "status": *sh.calibration.lock().unwrap()}))
}

async fn start_calibration(
    Of(sh): Of<Arc<Shared>>,
    Extension(c): Extension<Connection>,
) -> StatusCode {
    calibrate(sh, c.local.port());
    StatusCode::NO_CONTENT
}

async fn realign(Of(sh): Of<Arc<Shared>>) -> StatusCode {
    sh.realign.store(true, Relaxed);
    StatusCode::NO_CONTENT
}

// The files may be on a network drive, which must not stop the other pages.

async fn driver_version(Of(sh): Of<Arc<Shared>>) -> String {
    spawn_blocking(move || sh.driver_version())
        .await
        .unwrap_or_default()
}

async fn driver(Of(sh): Of<Arc<Shared>>, Extension(c): Extension<Connection>) -> Response {
    let make = move || {
        let zip = std::fs::read(&sh.driver_zip).ok()?;
        let version = sh.driver_version();
        let zip = set_driver_hosts(zip, &version, &driver_hosts(c.local.ip(), sh.lan));
        Some((version, zip))
    };
    let Ok(Some((version, zip))) = spawn_blocking(make).await else {
        let msg = "driver not built: run driver/build.sh";
        return (StatusCode::NOT_FOUND, msg).into_response();
    };
    let name = format!("attachment; filename=\"fbt-driver-{version}.zip\"");
    let headers = [
        (header::CONTENT_TYPE, "application/zip".to_string()),
        (header::CONTENT_DISPOSITION, name),
    ];
    (headers, zip).into_response()
}

async fn frames(
    ws: WebSocketUpgrade,
    headers: HeaderMap,
    Of(sh): Of<Arc<Shared>>,
    Extension(c): Extension<Connection>,
) -> Response {
    if !own_page(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    ws.max_message_size(1024)
        .max_frame_size(1024)
        .on_upgrade(move |socket| async move {
            watch(socket, sh.latest.subscribe()).await;
            drop(c);
        })
}

/// Sends the newest update again and again until the page is gone.
async fn watch(mut socket: WebSocket, mut latest: watch::Receiver<Latest>) {
    // The page wants to know at once how things are.
    latest.mark_changed();
    let mut due = Instant::now();
    loop {
        let next = async {
            sleep_until(due).await;
            timeout(Duration::from_secs(2), latest.changed()).await
        };
        let changed = tokio::select! {
            got = socket.recv() => match got {
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
                // Our page never sends anything. Reading it all would keep the other pages waiting.
                _ => return,
            },
            r = next => r.is_ok(),
        };
        due = Instant::now() + PERIOD;
        let u = latest.borrow_and_update().clone().filter(|_| changed);
        let jpeg = jpeg(&u, 640, 70).await;
        // While nothing is new, nil shows the page that the line is up.
        let packet = u.as_ref().map(|u| Packet {
            state: &u.state,
            jpeg: jpeg.as_deref(),
        });
        let Ok(bytes) = rmp_serde::to_vec_named(&packet) else {
            return;
        };
        let sent = socket.send(Message::Binary(bytes.into()));
        if !matches!(timeout(Duration::from_secs(5), sent).await, Ok(Ok(()))) {
            return;
        }
    }
}

/// The picture as a JPEG. One that the camera did not compress is made at most about `width` wide.
async fn jpeg(u: &Latest, width: usize, quality: u8) -> Option<Cow<'_, [u8]>> {
    let u = u.as_ref()?;
    if let Picture::Jpeg(j) = u.picture.as_ref()? {
        return Some(j.into());
    }
    let u = u.clone();
    let make = move || match &u.picture {
        Some(Picture::Pixels(f)) => encode(f, width, quality).ok(),
        _ => None,
    };
    spawn_blocking(make).await.ok()?.map(Cow::Owned)
}

fn encode(f: &Frame, width: usize, quality: u8) -> std::io::Result<Vec<u8>> {
    let (across, down) = f.sent();
    let k = across.div_ceil(width).max(1);
    let (w, h) = (across / k, down / k);
    let mut px = Vec::with_capacity(w * h * 4);
    f.with_pixels(|data| {
        for y in 0..h {
            for x in 0..w {
                let o = (y * k * across + x * k) * 4;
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

    #[test]
    fn only_own_pages_may_watch() {
        let ok = |host: &str, origin: Option<&str>| {
            let mut h = HeaderMap::new();
            h.insert(header::HOST, host.parse().unwrap());
            if let Some(o) = origin {
                h.insert(header::ORIGIN, o.parse().unwrap());
            }
            own_name(host) && own_page(&h)
        };
        for host in [
            "192.168.55.1:8080",
            "[::1]:8080",
            "localhost",
            "jetson.local:8080",
        ] {
            assert!(ok(host, Some(&format!("http://{host}"))), "{host}");
        }
        assert!(!ok("192.168.55.1:8080", Some("http://evil.example")));
        assert!(!ok("192.168.55.1:8080", None));
        assert!(!ok("evil.example:8080", Some("http://evil.example:8080")));
    }
}
