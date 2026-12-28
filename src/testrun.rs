//! For tests: somebody with a headset and controllers in front of a camera. All numbers are made up.
use crate::calib::CamPose;
use crate::pose::Keypoint;
use crate::solve::{Lens, V3};
use crate::steamvr::{self, Device, Packet};
use crate::tracking::{Input, Setup, BODY};
use crate::web::Settings;
use std::time::{Duration, Instant};

const SIZE: (usize, usize) = (1280, 720);
/// What a test reads must have been written, also while the disk is busy with something else.
pub const PATIENT: Duration = Duration::from_secs(60);
/// The camera shows the world as it was this long ago, s.
const LAG: f64 = 0.04;
/// Somebody 1.7 m tall: to the right, height above the floor, to the front, m. Left joints; the
/// right ones are their mirror image. The hands hang down.
const JOINTS: [(usize, V3); 11] = [
    (1, [-0.03, 1.59, 0.0]),
    (3, [-0.07, 1.57, -0.08]),
    (5, [-0.18, 1.39, -0.11]),
    (7, [-0.21, 1.08, -0.12]),
    (9, [-0.22, 0.84, -0.05]),
    (11, [-0.09, 0.90, -0.11]),
    (13, [-0.10, 0.49, -0.08]),
    (15, [-0.10, 0.08, -0.12]),
    (17, [-0.12, 0.02, 0.05]),
    (18, [-0.16, 0.02, 0.02]),
    (19, [-0.10, 0.02, -0.17]),
];

/// What `Input` borrows.
pub struct Shot {
    /// When it arrived, s.
    pub t: f64,
    pub at: Instant,
    pub camera_t: f64,
    pub ready: Instant,
    pub keypoints: Vec<Keypoint>,
    pub packets: Vec<Packet>,
    pub realign: bool,
    pub settings: Settings,
    pub lens: Option<Lens>,
}

impl Shot {
    pub fn input(&self) -> Input<'_> {
        Input {
            at: self.at,
            camera_t: self.camera_t,
            ready: self.ready,
            size: SIZE,
            keypoints: &self.keypoints,
            packets: &self.packets,
            realign: self.realign,
            settings: self.settings,
            lens: self.lens,
        }
    }
}

/// What happens when. Times are in seconds.
pub struct Plan {
    pub secs: f64,
    /// The camera sends no pictures, and its clock starts again after that.
    pub unplugged: [f64; 2],
    /// The driver sends nothing.
    pub silent: [f64; 2],
    /// It sends packets without the HMD.
    pub taken_off: [f64; 2],
    /// Nobody is in the picture.
    pub away: [f64; 2],
    pub arms_out: [f64; 2],
    pub realign: f64,
    pub settings: f64,
    pub lens: f64,
}

impl Plan {
    /// Nothing special happens.
    pub fn quiet(secs: f64) -> Self {
        let never = [f64::INFINITY; 2];
        Self {
            secs,
            unplugged: never,
            silent: never,
            taken_off: never,
            away: never,
            arms_out: never,
            realign: f64::INFINITY,
            settings: f64::INFINITY,
            lens: f64::INFINITY,
        }
    }
}

/// The camera: 2.2 m in front of the middle, 1.5 m up, tilted down.
pub fn setup() -> Setup {
    let a = std::f64::consts::PI + 0.2;
    let (s, c) = a.sin_cos();
    let [x, y, z] = [0.1, 1.5, 2.2];
    let t = [-x, -(c * y - s * z), -(s * y + c * z)];
    let text = format!("{a} 0 0 {} {} {} {LAG} 0.001 0.001 1.59", t[0], t[1], t[2]);
    Setup {
        tuning: Default::default(),
        shape: Default::default(),
        camera: CamPose::parse(&text),
    }
}

/// Where the HMD is, in Unity axes.
fn walk(t: f64) -> V3 {
    let [x, z] = [0.4 * (t * 1.1).cos(), 0.4 * (t * 0.7).sin()];
    [x as f32, (1.59 + 0.02 * (t * 5.0).sin()) as f32, z as f32]
}

fn within(t: f64, [from, to]: [f64; 2]) -> bool {
    (from..to).contains(&t)
}

/// The joints at a time, in Unity axes. The person faces the camera, to -z.
fn joints(t: f64, p: &Plan) -> [V3; BODY] {
    let hmd = walk(t);
    let mut out = [hmd; BODY];
    for (i, [side, up, front]) in JOINTS {
        let [side, up] = match i {
            7 if within(t, p.arms_out) => [-0.42, 1.38],
            9 if within(t, p.arms_out) => [-0.66, 1.37],
            _ => [side, up],
        };
        // The feet stay on the floor.
        let up = if i < 13 { up + hmd[1] - 1.59 } else { up };
        let right = if i < 17 { i + 1 } else { i + 3 };
        out[i] = [hmd[0] - side, up, hmd[2] - front];
        out[right] = [hmd[0] + side, up, hmd[2] - front];
    }
    out
}

/// What the driver sends.
fn devices(t: f64, p: &Plan) -> [Option<Device>; 3] {
    let j = joints(t, p);
    let raw = |[x, y, z]: V3| [x, y, -z];
    let a = (std::f64::consts::PI + 0.3 * (t * 0.5).sin()) as f32 / 2.0;
    let hmd = Device {
        what: 0,
        pos: raw(walk(t)),
        rot: [0.0, a.sin(), 0.0, a.cos()],
    };
    let hand = |side: usize| {
        let rot = [0.0, 0.0, 0.0, 1.0];
        let (w, o) = (raw(j[9 + side]), raw(steamvr::wrist(side, [0.0; 3], rot)));
        Device {
            what: 1 + side as u32,
            pos: std::array::from_fn(|i| w[i] - o[i]),
            rot,
        }
    };
    let hmd = (!within(t, p.taken_off)).then_some(hmd);
    [hmd, Some(hand(0)), Some(hand(1))]
}

/// Long ago, unlike in a replay: a solver that looks at a clock would tell the difference.
pub fn long_ago() -> Instant {
    Instant::now() - Duration::from_secs(3600)
}

/// `t0` is when the program started.
pub fn shots(p: &Plan, t0: Instant) -> Vec<Shot> {
    let when = |t: f64| t0 + Duration::from_secs_f64(t);
    let mut seed = 1u32;
    // -0.5 to 0.5.
    let mut noise = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f64 / (1 << 24) as f64 - 0.5
    };
    let cam = setup().camera.unwrap();
    let f = SIZE.0 as f32 / 2.0 / 35f32.to_radians().tan();
    let (mut out, mut sent, mut clock) = (vec![], 0.0, 0.0);
    let mut before = 0.0;
    for i in 0..(p.secs * 40.0) as u32 {
        let t = 0.5 + i as f64 * 0.025 + 0.002 * noise();
        if within(t, p.unplugged) {
            clock = p.unplugged[1];
            continue;
        }
        // The program looks for packets a little later than the picture arrives.
        let looked = t + 0.006 + 0.002 * noise();
        let mut packets = vec![];
        while sent < looked {
            // Left over from while there was no camera: the program drops them.
            if !within(sent, p.silent) && looked - sent < 0.5 {
                packets.push(Packet {
                    at: when(sent),
                    version: 0x010203,
                    devices: devices(sent, p),
                });
            }
            sent += 0.01 + 0.001 * noise();
        }
        let mut keypoints = vec![];
        if !within(t, p.away) {
            keypoints.extend(joints(t - LAG, p).map(|j| {
                let [x, y, z] = cam.to_cam(j);
                Keypoint {
                    u: SIZE.0 as f32 / 2.0 + f * x / z + 2.0 * noise() as f32,
                    v: SIZE.1 as f32 / 2.0 + f * y / z + 2.0 * noise() as f32,
                    z: (z - 2.3) + 0.1 * noise() as f32,
                    score: 0.85 + 0.2 * noise() as f32,
                }
            }));
        }
        let mut settings = Settings::default();
        if t > p.settings {
            settings.apply("user_height=1.73&elbows=1");
        }
        // About what a lens of this angle does that is no pinhole.
        let lens = format!("1280 720 {f} {f} 640 360 0.01 0 0 0");
        out.push(Shot {
            t,
            at: when(t),
            camera_t: t - clock,
            ready: when(looked + 0.012 + 0.004 * noise()),
            keypoints,
            packets,
            realign: within(p.realign, [before, t]),
            settings,
            lens: Lens::parse(&lens).filter(|_| t > p.lens),
        });
        before = t;
    }
    out
}
