//! Everything that happens to a frame after the network: from its keypoints and what SteamVR sent
//! to the trackers. The live program and `fbt replay` both run exactly this. Times therefore come in
//! with the frame, and nothing in here may look at a clock or read a file.
use crate::calib::{Calib, CamPose};
use crate::detect::Box4;
use crate::pose::{self, Keypoint};
use crate::shape::Shape;
use crate::smooth::Pose;
use crate::solve::{self, Camera, Lens, V3};
use crate::stand::Stand;
use crate::steamvr::{self, Packet, TRACKERS};
use crate::web::Settings;
use crate::{filter, legs, osc};
use std::time::{Duration, Instant};

pub const BODY: usize = 23;
/// SteamVR may have been started again, with another origin, if its driver was silent this long.
const NEW_SESSION: Duration = Duration::from_secs(5);

/// How keypoints are judged and smoothed.
#[derive(Clone, Copy, Debug, PartialEq, clap::Args)]
pub struct Tuning {
    /// Keypoint confidence threshold
    #[arg(long, default_value_t = Self::default().thr)]
    pub thr: f32,
    /// Smoothing: lower is steadier but laggier
    #[arg(long, default_value_t = Self::default().min_cutoff)]
    pub min_cutoff: f32,
    /// Smoothing: higher follows fast motion more closely
    #[arg(long, default_value_t = Self::default().beta)]
    pub beta: f32,
    /// Smoothing of depth, which is several times noisier than the image position
    #[arg(long, default_value_t = Self::default().depth_cutoff)]
    pub depth_cutoff: f32,
    #[arg(long, default_value_t = Self::default().depth_beta)]
    pub depth_beta: f32,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            thr: 0.35,
            min_cutoff: 3.0,
            beta: 1.5,
            depth_cutoff: 0.7,
            depth_beta: 0.3,
        }
    }
}

impl Tuning {
    pub fn fields(&mut self) -> [(&'static str, &mut f32); 5] {
        [
            ("thr", &mut self.thr),
            ("min_cutoff", &mut self.min_cutoff),
            ("beta", &mut self.beta),
            ("depth_cutoff", &mut self.depth_cutoff),
            ("depth_beta", &mut self.depth_beta),
        ]
    }
}

/// What is known from the start.
#[derive(Clone, Copy, Debug)]
pub struct Setup {
    pub tuning: Tuning,
    pub shape: Shape,
    /// Where the camera stood last time. It is checked against the HMD before it is relied on.
    pub camera: Option<CamPose>,
}

/// One frame. Together with the ones before it, it decides everything that comes out.
pub struct Input<'a> {
    /// When the picture arrived.
    pub at: Instant,
    /// The camera's own clock, s.
    pub camera_t: f64,
    /// When the network was done with it.
    pub ready: Instant,
    /// Of the picture, pixels.
    pub size: (usize, usize),
    /// Empty if nobody is in the picture.
    pub keypoints: &'a [Keypoint],
    /// What SteamVR sent since the frame before.
    pub packets: &'a [Packet],
    /// Somebody asked to find the camera again.
    pub realign: bool,
    pub settings: Settings,
    pub lens: Option<Lens>,
}

#[derive(Default)]
pub struct Output {
    /// Where the person is.
    pub bbox: Option<Box4>,
    /// In camera space; empty if the pose cannot be used.
    pub joints: Vec<Option<V3>>,
    /// Where hips, chest and feet point, in camera space.
    pub facing: Option<[V3; 4]>,
    /// The camera in SteamVR's space, once known. Without it there are no trackers.
    pub place: Option<CamPose>,
    pub trackers: Trackers,
    /// What happened, and the numbers that go with it.
    pub events: Vec<(&'static str, String)>,
}

/// In SteamVR's space.
#[derive(Clone, Copy, Default)]
pub struct Trackers {
    /// Height of the floor, m.
    pub floor: Option<f32>,
    /// How much of the ideal standing pose is mixed in, 0 to 1.
    pub stand: f32,
    /// By the driver's slot.
    pub poses: [Option<Pose>; TRACKERS],
}

/// The state that one frame leaves behind for the next one.
pub struct Tracking {
    setup: Setup,
    pub calib: Calib,
    body: Body,
    stand: Stand,
    /// The last frame's time on the camera's clock and its arrival.
    last: Option<(f64, Instant)>,
    /// The last packet, and the last one with the HMD in it.
    heard: Option<Instant>,
    hmd_seen: Option<Instant>,
}

impl Tracking {
    pub fn new(setup: Setup) -> Self {
        let mut calib = Calib::new();
        calib.restore(setup.camera);
        Self {
            setup,
            calib,
            body: Body::new(&setup.tuning, setup.shape),
            stand: Stand::new(setup.shape),
            last: None,
            heard: None,
            hmd_seen: None,
        }
    }

    pub fn hmd_tracked(&self, now: Instant) -> bool {
        self.hmd_seen
            .is_some_and(|t| now.saturating_duration_since(t) < Duration::from_secs(1))
    }

    pub fn step(&mut self, i: &Input) -> Output {
        let mut out = Output::default();
        let dt = self.since_last(i.camera_t, i.at);
        for p in i.packets {
            if self.hear(p) {
                out.events.push(("new_session", String::new()));
            }
        }
        if i.realign {
            self.calib.recollect();
        }
        out.place = self.calib.step(dt.clamp(0.0, 0.2));
        match self.solve(i, out.place, dt) {
            Some(joints) => {
                out.joints = joints;
                out.facing = self.body.facing();
            }
            None => self.body = Body::new(&self.setup.tuning, self.setup.shape),
        }
        out.bbox = self.body.bbox;
        if let Some(c) = out.place {
            out.trackers = self.to_steamvr(i, &c, dt, &out);
        }
        for (what, c) in std::mem::take(&mut self.calib.news) {
            out.events.push((what, c.to_text().trim().into()));
        }
        out
    }

    /// Seconds since the frame before. The camera's clock runs more evenly than pictures arrive, but
    /// starts again at 0 when the camera is opened again.
    fn since_last(&mut self, camera_t: f64, at: Instant) -> f32 {
        let dt = match self.last.replace((camera_t, at)) {
            None => camera_t,
            Some((t, _)) if t <= camera_t => camera_t - t,
            Some((_, before)) => at.saturating_duration_since(before).as_secs_f64(),
        };
        dt as f32
    }

    /// Takes in what SteamVR sent. True if that began a new session.
    fn hear(&mut self, p: &Packet) -> bool {
        let new = self
            .heard
            .is_none_or(|t| p.at.saturating_duration_since(t) > NEW_SESSION);
        if new {
            self.calib.reset();
        }
        self.heard = Some(p.at);
        let [hmd, hands @ ..] = &p.devices;
        for (side, d) in hands.iter().enumerate() {
            if let Some(d) = d {
                let wrist = steamvr::wrist(side, d.pos, d.rot);
                self.calib.push_hand(p.at, side, wrist);
            }
        }
        if let Some(d) = hmd {
            let [x, y, z] = d.pos;
            self.hmd_seen = Some(p.at);
            self.calib.push_hmd(p.at, [x, y, -z]);
            if let Some(f) = steamvr::front(d.rot) {
                self.calib.push_facing(p.at, f);
            }
        }
        new
    }

    /// Camera-space joints, or None if there is no usable pose.
    fn solve(&mut self, i: &Input, place: Option<CamPose>, dt: f32) -> Option<Vec<Option<V3>>> {
        let (k, (w, h)) = (i.keypoints, i.size);
        if k.is_empty() {
            return None;
        }
        self.body.bbox = pose::body_box(k, self.setup.tuning.thr);
        let lens = i.lens.filter(|l| l.fits(w, h));
        let cam = match &lens {
            Some(l) => Camera::from_lens(w, h, l),
            None => Camera::from_hfov(w, h, i.settings.hfov),
        };
        // The overlay needs the original pixels, the solver the undistorted ones.
        let mut ideal = k.to_vec();
        if let Some(l) = &lens {
            cam.rectify(&mut ideal, l, w);
        }
        if self.hmd_tracked(i.ready) {
            if let Some(ray) = eyes(k, &ideal, &cam, i.size) {
                self.calib.push_head(i.at, ray);
            }
        }
        self.body.bbox?;
        let height = i.settings.user_height;
        let anchor = anchor(&self.calib, place, i.at, height);
        self.body
            .solve(&mut ideal, &cam, height, anchor, self.setup.tuning.thr, dt)
    }

    /// Moves the pose to SteamVR's space and makes trackers of it.
    fn to_steamvr(&mut self, i: &Input, c: &CamPose, dt: f32, out: &Output) -> Trackers {
        let (f, height) = (c.to_world(), i.settings.user_height);
        let mut world: Vec<_> = out.joints.iter().map(|p| p.map(&f)).collect();
        let mut facing = out.facing.map(|v| turned(v, &f));
        let floor = f([0.0; 3])[1] - c.height(height);
        let seen = self.calib.devices(i.at, floor);
        let stand = self.stand.step(seen, height, dt, &mut world, &mut facing);
        if world.is_empty() {
            world.resize(BODY, None);
        }
        Trackers {
            floor: Some(floor),
            stand,
            poses: steamvr::slots(&trackers(&world, facing, &i.settings)),
        }
    }
}

/// Trackers for these joints and directions, without the ones that are switched off.
pub fn trackers(joints: &[Option<V3>], facing: Option<[V3; 4]>, s: &Settings) -> Vec<osc::Tracker> {
    let mut out = osc::trackers(joints, facing);
    out.retain(|t| s.elbows > 0.5 || !matches!(t.id, "7" | "8"));
    out
}

/// Directions in the space that `f` maps camera space to.
pub fn turned(facing: [V3; 4], f: impl Fn(V3) -> V3) -> [V3; 4] {
    let o = f([0.0; 3]);
    facing.map(|v| solve::sub(f(v), o))
}

/// Maps camera space to that of the preview, which stands on the floor in front of the camera, with
/// or without an HMD.
pub fn to_preview(place: Option<CamPose>, s: &Settings) -> impl Fn(V3) -> V3 {
    let (high, pitch) = place.map_or((s.cam_height, s.cam_pitch), |c| {
        (c.height(s.user_height), c.pitch())
    });
    move |p| solve::to_room(p, high, pitch.to_radians())
}

/// Per-person tracking state, cleared whenever the person is lost.
struct Body {
    bbox: Option<Box4>,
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
    fn new(a: &Tuning, shape: Shape) -> Self {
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

    /// Where hips, chest and feet point.
    fn facing(&self) -> Option<[V3; 4]> {
        self.anchor.map(|_| self.legs.facing())
    }

    /// Camera-space joints, or None if the pose is unusable. Corrects the depths in `k`.
    fn solve(
        &mut self,
        k: &mut [Keypoint],
        cam: &Camera,
        height: f32,
        anchor: Option<legs::Anchor>,
        thr: f32,
        dt: f32,
    ) -> Option<Vec<Option<V3>>> {
        // Without hips there is no root to hang the body on, only guesses.
        if k[11].score.max(k[12].score) <= thr {
            return None;
        }
        self.anchor = match (anchor, self.anchor) {
            (Some(a), _) => Some((a, 0.0)),
            (None, Some((a, age))) if age + dt < 0.5 => Some((a, age + dt)),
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
pub fn eyes_seen(k: &[Keypoint], (w, h): (usize, usize)) -> bool {
    let m = 0.03 * h as f32;
    k.len() > 2
        && k[1..3].iter().all(|k| {
            k.score > 0.5 && k.u > m && k.v > m && k.u < w as f32 - m && k.v < h as f32 - m
        })
}

/// Direction of the middle of the eyes. A headset hides them, but the network still places
/// them well. `seen` holds the original pixels, `ideal` the undistorted ones.
fn eyes(
    seen: &[Keypoint],
    ideal: &[Keypoint],
    cam: &Camera,
    size: (usize, usize),
) -> Option<[f32; 2]> {
    let (l, r) = (cam.ray(&ideal[1]), cam.ray(&ideal[2]));
    eyes_seen(seen, size).then_some([(l[0] + r[0]) / 2.0, (l[1] + r[1]) / 2.0])
}

/// What the HMD tells about a frame that arrived at `at`.
fn anchor(
    calib: &Calib,
    place: Option<CamPose>,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testrun::{long_ago, setup, shots, Plan};

    #[test]
    fn a_new_camera_clock_does_not_keep_an_old_headset() {
        // The headset is gone just before the camera's clock starts again.
        for back in [2.1, 5.0] {
            let mut t = Tracking::new(setup());
            let plan = Plan {
                taken_off: [1.95, f64::INFINITY],
                unplugged: [2.0, back],
                ..Plan::quiet(back + 1.5)
            };
            for s in shots(&plan, long_ago()) {
                let bridged = t.step(&s.input()).facing.is_some();
                let short = s.t < 2.0 + 0.4;
                let long = s.t > 2.0 + 0.55;
                assert!(!(short && !bridged || long && bridged), "{:.3}", s.t);
            }
        }
    }
}
