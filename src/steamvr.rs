//! Link to the fbt SteamVR driver. The driver speaks first (HMD pose), we answer with trackers.
//! Wire format is little endian; keep in sync with driver/driver.cpp.
use crate::calib::Calib;
use crate::osc::Tracker;
use crate::smooth::{Pose, Track};
use crate::solve::V3;
use std::io::Write;
use std::net::{IpAddr, SocketAddr, UdpSocket};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const PORT: u16 = 39600;
const MAGIC_POSES: u32 = u32::from_le_bytes(*b"FBTP");
/// Head position only, sent by drivers from before they had a version.
const MAGIC_HMD: u32 = u32::from_le_bytes(*b"FBTH");
const FIRST_VERSION: u32 = 0x010000;
const MAGIC_TRACKERS: u32 = u32::from_le_bytes(*b"FBTT");
const TRACKERS: usize = 8;

/// Loopback and the USB cable's subnet are always allowed; anything else needs --lan.
pub fn peer_allowed(ip: IpAddr, lan: bool) -> bool {
    let ip = ip.to_canonical();
    lan || ip.is_loopback() || matches!(ip, IpAddr::V4(v) if v.octets()[..3] == [192, 168, 55])
}

/// Returns None for a malformed packet, Some(None) for a valid packet without a pose.
fn parse_hmd(m: &[u8]) -> Option<Option<V3>> {
    if m.len() != 20 {
        return None;
    }
    let w = |i: usize| -> [u8; 4] { std::array::from_fn(|k| m[i * 4 + k]) };
    if u32::from_le_bytes(w(0)) != MAGIC_HMD {
        return None;
    }
    let p: V3 = std::array::from_fn(|c| f32::from_le_bytes(w(2 + c)));
    if u32::from_le_bytes(w(1)) == 0 || p.iter().any(|v| !v.is_finite()) {
        return Some(None);
    }
    Some(Some([p[0], p[1], -p[2]]))
}

/// Something SteamVR tracks: 0 is the HMD, 1 and 2 the left and right controller.
#[derive(Debug, PartialEq)]
struct Device {
    what: u32,
    /// As in SteamVR's raw space, i.e. right-handed.
    pos: V3,
    rot: [f32; 4],
}

/// The driver's version and what is tracked, or None for a malformed packet.
fn parse(m: &[u8]) -> Option<(u32, Vec<Device>)> {
    if let Some(head) = parse_hmd(m) {
        let hmd = head.map(|[x, y, z]| Device {
            what: 0,
            pos: [x, y, -z],
            rot: [0.0; 4],
        });
        return Some((FIRST_VERSION, hmd.into_iter().collect()));
    }
    let u = |i: usize| {
        Some(u32::from_le_bytes(
            m.get(i * 4..i * 4 + 4)?.try_into().ok()?,
        ))
    };
    let (version, count) = (u(1)?, u(2)? as usize);
    if u(0)? != MAGIC_POSES || count > 3 || m.len() != 12 + 32 * count {
        return None;
    }
    (0..count)
        .map(|i| {
            let f = |k: usize| {
                u(3 + 8 * i + k)
                    .map(f32::from_bits)
                    .filter(|v| v.is_finite())
            };
            Some(Device {
                what: u(3 + 8 * i).filter(|w| *w < 3)?,
                pos: [f(1)?, f(2)?, f(3)?],
                rot: [f(4)?, f(5)?, f(6)?, f(7)?],
            })
        })
        .collect::<Option<_>>()
        .map(|d| (version, d))
}

/// Where a device with this OpenVR rotation faces: x and z are the level direction in Unity axes,
/// about 1 long and taken from its right side, which nodding does not move; y is the sine of the
/// angle at which it looks up. None without a rotation.
pub fn front([x, y, z, w]: [f32; 4]) -> Option<V3> {
    let right = [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * z - w * y)];
    let n = right[0].hypot(right[1]);
    let known = (x * x + y * y + z * z + w * w - 1.0).abs() < 0.1;
    (known && n > 0.3).then(|| [right[1] / n, 2.0 * (w * x - y * z), right[0] / n])
}

/// From the origin of a left controller to the wrist, m, in the controller's own axes (x right,
/// y up, z back). Measured with Quest Pro controllers over Virtual Desktop, against the camera.
const WRIST: V3 = [-0.040, 0.062, 0.143];

/// The wrist, in Unity axes, of the hand holding a controller; `side` is 1 for the right one.
pub fn wrist(side: usize, p: V3, [x, y, z, w]: [f32; 4]) -> V3 {
    let o = [
        if side == 1 { -WRIST[0] } else { WRIST[0] },
        WRIST[1],
        WRIST[2],
    ];
    let u = [x, y, z];
    let c = crate::solve::cross(u, o);
    let c = std::array::from_fn(|i| c[i] + w * o[i]);
    let d = crate::solve::cross(u, c);
    let [x, y, z] = std::array::from_fn(|i| p[i] + o[i] + 2.0 * d[i]);
    [x, y, -z]
}

/// Unity Euler degrees (Z, X, Y order) to an OpenVR quaternion x y z w.
fn openvr_quat(e: V3) -> [f32; 4] {
    let [(sx, cx), (sy, cy), (sz, cz)] = e.map(|d| (d.to_radians() / 2.0).sin_cos());
    let x = cy * sx * cz + sy * cx * sz;
    let y = sy * cx * cz - cy * sx * sz;
    let z = cy * cx * sz - sy * sx * cz;
    let w = cy * cx * cz + sy * sx * sz;
    // Mirroring z flips the rotation sense about x and y.
    [-x, -y, z, w]
}

/// What the sending thread needs, updated once per camera frame.
#[derive(Default)]
struct Output {
    peer: Option<SocketAddr>,
    tracks: [Track; TRACKERS],
}

fn packet(poses: impl Iterator<Item = (u32, Pose)>) -> Option<Vec<u8>> {
    let mut m = Vec::with_capacity(8 + 36 * TRACKERS);
    m.extend_from_slice(&MAGIC_TRACKERS.to_le_bytes());
    m.extend_from_slice(&[0; 4]);
    let mut count = 0u32;
    for (id, p) in poses {
        m.extend_from_slice(&id.to_le_bytes());
        m.extend_from_slice(&1u32.to_le_bytes());
        for v in p {
            m.extend_from_slice(&v.to_le_bytes());
        }
        count += 1;
    }
    m[4..8].copy_from_slice(&count.to_le_bytes());
    (count > 0).then_some(m)
}

/// Sends poses at a fixed rate, independent of the camera and the network's speed.
fn sender(sock: UdpSocket, out: Arc<Mutex<Output>>, rate: f32) {
    let period = Duration::from_secs_f32(1.0 / rate.clamp(30.0, 500.0));
    let mut next = Instant::now();
    loop {
        next += period;
        let now = Instant::now();
        match next.checked_duration_since(now) {
            Some(d) => std::thread::sleep(d),
            None => next = now, // fell behind: do not catch up with a burst
        }
        let (peer, msg) = {
            let o = out.lock().unwrap();
            let Some(peer) = o.peer else { continue };
            let now = Instant::now();
            let poses = (1u32..)
                .zip(&o.tracks)
                .filter_map(|(id, t)| Some((id, t.at(now)?)));
            (peer, packet(poses))
        };
        if let Some(m) = msg {
            let _ = sock.send_to(&m, peer);
        }
    }
}

/// A received packet with its arrival time; long ones are cut, which makes them invalid.
type Packet = (Instant, SocketAddr, usize, [u8; 128]);

/// Timestamps packets as they arrive rather than when the next camera frame is processed.
fn receiver(sock: UdpSocket, tx: SyncSender<Packet>) {
    loop {
        let mut b = [0u8; 128];
        match sock.recv_from(&mut b) {
            // A full queue means a flood; dropping is fine.
            Ok((n, from)) => drop(tx.try_send((Instant::now(), from, n, b))),
            Err(_) => std::thread::sleep(Duration::from_millis(5)),
        }
    }
}

pub struct Link {
    rx: Receiver<Packet>,
    log: Option<(Instant, std::io::BufWriter<std::fs::File>)>,
    lan: bool,
    peer: Option<(SocketAddr, Instant)>,
    hmd_seen: Option<Instant>,
    version: u32,
    pub calib: Calib,
    /// Longest recent silence between HMD packets, a measure of network trouble; decays.
    gap: Duration,
    out: Arc<Mutex<Output>>,
}

impl Link {
    pub fn new(lan: bool, rate: f32) -> std::io::Result<Self> {
        let sock = UdpSocket::bind(("0.0.0.0", PORT))?;
        let (tx, rx) = sync_channel(256);
        {
            let sock = sock.try_clone()?;
            std::thread::spawn(move || receiver(sock, tx));
        }
        let out = Arc::new(Mutex::new(Output::default()));
        {
            let out = out.clone();
            std::thread::spawn(move || sender(sock, out, rate));
        }
        Ok(Self {
            rx,
            log: None,
            lan,
            peer: None,
            hmd_seen: None,
            version: 0,
            calib: Calib::new(),
            gap: Duration::ZERO,
            out,
        })
    }

    pub fn record(&mut self, path: &std::path::Path) -> std::io::Result<()> {
        let f = std::io::BufWriter::new(std::fs::File::create(path)?);
        self.log = Some((Instant::now(), f));
        Ok(())
    }

    /// `at` is when the frame arrived, `pts` its camera timestamp.
    pub fn record_frame(&mut self, at: Instant, pts: f64, k: &[crate::pose::Keypoint]) {
        if let Some((t0, w)) = &mut self.log {
            let _ = write!(w, "F {:.4} {pts:.4}", at.duration_since(*t0).as_secs_f64());
            for p in k.iter().take(23) {
                let _ = write!(w, " {:.1} {:.1} {:.3} {:.2}", p.u, p.v, p.z, p.score);
            }
            let _ = writeln!(w);
            let _ = w.flush();
        }
    }

    pub fn connected(&self) -> bool {
        self.peer
            .is_some_and(|(_, t)| t.elapsed() < Duration::from_secs(1))
    }

    /// Version of the connected driver.
    pub fn driver_version(&self) -> String {
        if !self.connected() {
            return String::new();
        }
        let [_, a, b, c] = self.version.to_be_bytes();
        format!("{a}.{b}.{c}")
    }

    pub fn hmd_gap(&self) -> Duration {
        self.gap
    }

    pub fn hmd_tracked(&self) -> bool {
        self.hmd_seen
            .is_some_and(|t| t.elapsed() < Duration::from_secs(1))
    }

    /// Drain incoming HMD poses. Call once per frame, even without a person in view.
    pub fn poll(&mut self) {
        let silent = self.peer.map_or(Duration::ZERO, |(_, t)| t.elapsed());
        self.gap = self.gap.mul_f32(0.98).max(silent);
        // Bounded so that a flood cannot stall tracking.
        for _ in 0..256 {
            let Ok((now, from, n, buf)) = self.rx.try_recv() else {
                break;
            };
            // Left over from while the networks were loading.
            if now.elapsed() > Duration::from_millis(500) {
                continue;
            }
            let other = self.connected() && self.peer.is_some_and(|(p, _)| p != from);
            if other || !peer_allowed(from.ip(), self.lan) {
                continue;
            }
            let Some((version, devices)) = parse(&buf[..n]) else {
                continue;
            };
            let pose = devices.iter().find(|d| d.what == 0).map(|d| {
                let [x, y, z] = d.pos;
                [x, y, -z]
            });
            if let Some((t0, w)) = &mut self.log {
                let [x, y, z] = pose.unwrap_or([f32::NAN; 3]);
                let t = now.duration_since(*t0).as_secs_f64();
                let _ = writeln!(w, "H {t:.4} {x:.4} {y:.4} {z:.4}");
                for d in devices.iter().filter(|d| d.rot != [0.0; 4]) {
                    let ([x, y, z], [a, b, c, q]) = (d.pos, d.rot);
                    let _ = writeln!(
                        w,
                        "P {t:.4} {} {x:.4} {y:.4} {z:.4} {a:.4} {b:.4} {c:.4} {q:.4}",
                        d.what
                    );
                }
            }
            if !self.connected() {
                let [_, a, b, c] = version.to_be_bytes();
                eprintln!("SteamVR driver {a}.{b}.{c} connected from {from}");
                // A new SteamVR session may have a different origin.
                if self
                    .peer
                    .is_none_or(|(_, t)| t.elapsed() > Duration::from_secs(5))
                {
                    self.calib.reset();
                }
            }
            self.peer = Some((from, now));
            self.version = version;
            for d in devices.iter().filter(|d| d.what > 0) {
                let side = d.what as usize - 1;
                self.calib.push_hand(now, side, wrist(side, d.pos, d.rot));
            }
            if let Some(p) = pose {
                self.hmd_seen = Some(now);
                self.calib.push_hmd(now, p);
                if let Some(f) = devices
                    .iter()
                    .find(|d| d.what == 0)
                    .and_then(|d| front(d.rot))
                {
                    self.calib.push_facing(now, f);
                }
            }
        }
    }

    /// Hand over the poses of a new camera frame, in SteamVR raw space with Unity axes;
    /// the sending thread takes it from there.
    pub fn send(&mut self, trackers: &[Tracker]) {
        let mut out = self.out.lock().unwrap();
        let now = Instant::now();
        out.peer = self
            .peer
            .filter(|(_, t)| t.elapsed() < Duration::from_secs(1))
            .map(|(p, _)| p);
        let body_yaw = trackers
            .iter()
            .find(|t| t.id == "1")
            .and_then(|t| t.rot)
            .map_or(0.0, |r| r[1]);
        for t in trackers {
            // The head has no slot: the HMD knows better.
            let Some(track) =
                t.id.parse::<usize>()
                    .ok()
                    .and_then(|id| out.tracks.get_mut(id.checked_sub(1)?))
            else {
                continue;
            };
            let p = t.pos;
            // Elbows have no measured rotation; follow the hips' heading.
            let r = t.rot.unwrap_or([0.0, body_yaw, 0.0]);
            let q = openvr_quat(r);
            track.push(now, [p[0], p[1], -p[2], q[0], q[1], q[2], q[3]]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rotate v by a right-handed quaternion.
    fn rot(q: [f32; 4], v: V3) -> V3 {
        let u = [q[0], q[1], q[2]];
        let c = crate::solve::cross(u, v);
        let c = std::array::from_fn(|i| c[i] + q[3] * v[i]);
        let d = crate::solve::cross(u, c);
        std::array::from_fn(|i| v[i] + 2.0 * d[i])
    }

    #[test]
    fn quaternion_matches_unity_convention() {
        let near = |a: V3, b: V3| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);
        // Forward is -z in OpenVR. Yaw +90 looks right; pitch +90 looks down; roll +90 sends right up.
        assert!(near(
            rot(openvr_quat([0.0, 90.0, 0.0]), [0.0, 0.0, -1.0]),
            [1.0, 0.0, 0.0]
        ));
        assert!(near(
            rot(openvr_quat([90.0, 0.0, 0.0]), [0.0, 0.0, -1.0]),
            [0.0, -1.0, 0.0]
        ));
        assert!(near(
            rot(openvr_quat([0.0, 0.0, 90.0]), [1.0, 0.0, 0.0]),
            [0.0, 1.0, 0.0]
        ));
        // Order: pitch is applied before yaw.
        assert!(near(
            rot(openvr_quat([90.0, 90.0, 0.0]), [0.0, 1.0, 0.0]),
            [1.0, 0.0, 0.0]
        ));
    }

    #[test]
    fn hmd_faces() {
        // Whatever the nod, the level direction is that of the yaw.
        for (pitch, turn) in [(0.0, 0.0), (60.0, 90.0), (-40.0, -135.0), (80.0, 30.0)] {
            let f = front(openvr_quat([pitch, turn, 0.0])).unwrap();
            let (s, c) = f32::to_radians(turn).sin_cos();
            assert!(
                (f[0] - s).abs() < 1e-4 && (f[2] - c).abs() < 1e-4,
                "{f:?} {turn}"
            );
            assert!(
                (f[1] + f32::to_radians(pitch).sin()).abs() < 1e-4,
                "{f:?} {pitch}"
            );
        }
        assert!(front([0.0; 4]).is_none());
    }

    #[test]
    fn wrist_is_behind_the_controller() {
        // Pointing right (yaw 90): the wrist is to the left, and a left hand's leans forward.
        let w = wrist(0, [1.0, 1.0, 1.0], openvr_quat([0.0, 90.0, 0.0]));
        let want = [1.0 - WRIST[2], 1.0 + WRIST[1], -1.0 - WRIST[0]];
        assert!(
            (0..3).all(|i| (w[i] - want[i]).abs() < 1e-5),
            "{w:?} {want:?}"
        );
    }

    #[test]
    fn peers() {
        let ip = |s: &str| s.parse().unwrap();
        assert!(peer_allowed(ip("192.168.55.100"), false) && peer_allowed(ip("127.0.0.1"), false));
        assert!(!peer_allowed(ip("192.168.1.5"), false) && peer_allowed(ip("192.168.1.5"), true));
    }

    #[test]
    fn rejects_malformed_packets() {
        assert!(parse(&[0; 20]).is_none() && parse(b"FBTH").is_none() && parse(b"FBTP").is_none());
    }

    /// Against the real driver code: run beside driver/test/mock_host in a network of its own
    /// (`unshare -rn`), cargo test --release talks_to_the_driver -- --ignored --nocapture
    #[test]
    #[ignore]
    fn talks_to_the_driver() {
        let mut link = Link::new(false, 180.0).unwrap();
        let t = Tracker {
            id: "1",
            pos: [1.0, 2.0, 3.0],
            rot: Some([0.0, 90.0, 0.0]),
        };
        for _ in 0..200 {
            link.poll();
            link.send(std::slice::from_ref(&t));
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(link.connected() && link.hmd_tracked());
        eprintln!("driver {}", link.driver_version());
    }

    #[test]
    fn reads_old_and_new_drivers() {
        let bytes = |v: &[u32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let f = f32::to_bits;
        let old = bytes(&[MAGIC_HMD, 1, f(1.0), f(2.0), f(3.0)]);
        let (v, d) = parse(&old).unwrap();
        assert_eq!((v, d[0].pos), (FIRST_VERSION, [1.0, 2.0, 3.0]));
        let q = [0, 0, 0, f(1.0)];
        let mut new = vec![MAGIC_POSES, 0x010203, 2];
        for what in [0, 2] {
            new.extend([what, f(1.0), f(2.0), f(3.0)]);
            new.extend(q);
        }
        let (v, d) = parse(&bytes(&new)).unwrap();
        assert_eq!((v, d.len(), d[1].what), (0x010203, 2, 2));
        assert_eq!(
            (d[1].pos, d[1].rot),
            ([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0])
        );
        assert!(parse(&bytes(&new[..18])).is_none());
        assert_eq!(
            parse(&bytes(&[MAGIC_POSES, 0x010203, 0])).unwrap().1,
            vec![]
        );
    }
}
