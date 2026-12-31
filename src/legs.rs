//! Body pose from 2D keypoints and the HMD's true position. The network's depth is not used: on
//! legs it is mostly noise. Depth follows from the distance of the head, the lengths of the bones,
//! the floor, and from how little it can change between two frames.
//!
//! Known limit: seen by one camera, a foot lifted slightly looks the same as one set further
//! back. Feet that could be standing are taken to be standing.
use crate::filter::{Gate, OneEuro};
use crate::shape::Shape;
use crate::solve::{cross, norm, sub, V3};

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: V3, k: f32) -> V3 {
    a.map(|v| v * k)
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Joints of a foot, shares of the stature: their distances, and those to the ankle and the floor.
const FOOT: [(usize, usize, f32); 3] = [(0, 1, 0.045), (0, 2, 0.125), (1, 2, 0.120)];
const FOOT_ANKLE: [f32; 3] = [0.105, 0.095, 0.055];
const FOOT_H: [f32; 3] = [0.012, 0.012, 0.020];

/// Keypoints below this confidence hardly count.
const THR: f32 = 0.35;
/// One-Euro filter on the pixels, taken as metres at 2 m.
const MIN_CUTOFF: f32 = 3.0;
const BETA: f32 = 3.0;
/// Pixel noise at full confidence.
const PX: f32 = 2.0;
/// Bone length, m.
const BONE: f32 = 0.02;
/// Shoulders behind the HMD, m, when looking ahead, and how much further when looking down:
/// the HMD then swings out in front of the neck. NECK is how much that varies.
const NECK_BACK: f32 = 0.13;
const NECK_DOWN: f32 = 0.11;
const NECK: f32 = 0.05;
/// Hips in front of or behind the shoulders, m, and how much more per m of ducking.
const LEAN: f32 = 0.05;
const LEAN_DUCK: f32 = 0.6;
/// Height of a standing person's HMD as a share of the stature.
const EYES: f32 = 0.935;
/// Wrist against its place behind the controller, m of depth. Controllers further than HAND_OFF from
/// where the camera sees the wrist are lying somewhere or in the other hand.
const HAND: f32 = 0.02;
/// How far the depth of the elbow may then change within FRAME, m.
const ELBOW: f32 = 0.05;
const HAND_OFF: f32 = 0.12;
/// Shoulders or hips this much too near, m, are in the wrong one of two possible places.
const ASTRAY: f32 = 0.12;
/// Someone whose HMD is this much lower than when standing, m, leans forward.
const BOW: f32 = 0.10;
/// Hips turned relative to the shoulders, m of depth difference.
const TWIST: f32 = 0.03;
/// One hip higher than the other, m. From a raised camera, hips that tilt look like hips that turn.
const LEVEL: f32 = 0.02;
/// Torso turned relative to the feet: depth difference as a share of the width. One camera cannot
/// tell a torso turned left from one turned right; the feet on the floor can.
const TURN: f32 = 0.35;
/// The feet lie on the floor and show their direction well. Without anything better the chest faces
/// where they point, plus whatever the shoulders' depth shows beyond DEAD, degrees.
const DEAD: f32 = 12.0;
/// The same for the HMD, whose turn counts for half of the chest's; people look around.
const LOOK: f32 = 20.0;
/// Better is this: shoulders are equally high, give or take SHOULDERS m, so from above or below the
/// picture shows which is nearer. A raised elbow lifts its shoulder by up to SHRUG m, and shoulders
/// tilt with a torso that leans to the side, by LEANING of its angle.
const SHOULDERS: f32 = 0.02;
const SHRUG: f32 = 0.06;
const LEANING: f32 = 0.5;
/// Hips are too narrow for that. They take part in the turn of the chest: this share of it when
/// standing and when seated.
const HIPS_FOLLOW: [f32; 2] = [0.65, 0.25];
/// Time constant for these, s.
const TURN_TIME: f32 = 0.15;
/// Time constant for the direction of the feet, s, and how flat a foot has to be, m.
const HEADING_TIME: f32 = 0.3;
const FLAT: f32 = 0.10;
/// Of someone who sits, with crossed legs perhaps, the thighs show the direction instead. Sitting
/// begins at the first and is complete at the second share of the thigh that is level.
const SEATED: [f32; 2] = [0.75, 0.92];
/// The angle of the ankle cannot be measured well enough. A foot lies flat on the floor, and the
/// higher it is raised, in units of RAISED m, the more it is held at a right angle to the shin and
/// turns with the hips. STANCE_TIME is the time constant for its direction on the floor, s; the
/// measured one keeps the share AIR in the air.
const RAISED: f32 = 0.06;
const STANCE_TIME: f32 = 0.2;
const AIR: f32 = 0.1;
/// The solution shortens legs by 2 to 3 cm when the HMD sinks a little. An avatar's legs cannot get
/// shorter: its knees would bend by 25 degrees. The hips are therefore raised, up to RISE m, until
/// standing legs have their length at the bend that the knees really show. RISE_TIME smooths it, s.
const RISE: f32 = 0.05;
const RISE_TIME: f32 = 0.1;
/// Pull of a low, slow foot to the floor: strength in m, gone at FLOOR_WIDTH m, weaker from
/// FLOOR_SPEED m/s.
const FLOOR: f32 = 0.02;
const FLOOR_WIDTH: f32 = 0.15;
const FLOOR_SPEED: f32 = 0.4;
/// Below the floor, m.
const BELOW: f32 = 0.01;
/// Knees stay in front of the line from hip to ankle, m.
const KNEE: f32 = 0.02;
const KNEE_MIN: f32 = 0.01;
/// How much depth may change within FRAME, m per s of it: when still, plus per m/s across the
/// picture. It adds up like independent steps, with the root of the time, so that depth is
/// corrected at the same speed whatever the number of pictures per second.
const DEPTH_STILL: f32 = 0.4;
const DEPTH_MOVE: f32 = 1.0;
/// Time between pictures for which these were chosen, s. They came every 8 or 16 ms, and the longer
/// ones counted more.
const FRAME: f32 = 0.014;
// Choice between mirror-image leg poses.
/// A foot this many leg lengths from the hip may be standing.
const REACH: f32 = 1.25;
/// Knee behind the hip, m, plus per m/s of walking forward, before the leg counts as mirrored.
const EXT: f32 = 0.08;
const EXT_V: f32 = 0.3;
const BRANCH_SD: f32 = 0.1;
/// A foot set back and one lifted look the same. The height of a foot therefore follows from how
/// far back it would stand, compared to where this person usually has it: up to PLANTED, m, it is
/// on the floor, beyond that it is lifted, going up and LIFT_FORWARD of that forward. There
/// are no modes to switch between.
const PLANTED: f32 = 0.05;
const LIFT_FORWARD: f32 = 0.3;
const LIFT_MAX: f32 = 0.9;
/// How certain that is, m. Seen from low down, along rays that fall by less than SHALLOW, a lifted
/// foot shows its height but not its depth. The bones know that better, so the uncertainty grows by
/// LIFTED per m of height.
const FOOT_SD: f32 = 0.03;
const SHALLOW: f32 = 0.5;
const LIFTED: f32 = 3.0;
/// The usual place is learnt within PLACE seconds from a foot that rests, and hardly at all from
/// one that moves. Standing feet drift by 0.01 to 0.03 m/s in the picture, raised ones cannot be
/// held that still: 0.15 and more. REST lies between.
const PLACE: f32 = 0.3;
const PLACE_AWAY: f32 = 12.0;
const REST: f32 = 0.05;
const REST_TIME: f32 = 0.15;
/// Most of all when sitting, a foot rises along the line of sight when the knee is raised, and only the
/// knee shows it: at the end of the thigh it is too high for the shin to reach the floor. The gap has
/// to exceed GAP, m, because hips and bones are not known better, and counts in full from twice that.
/// The knee may be in two places. Wrong are those behind the leg by more than BEHIND, m, and less
/// likely, by the share STAY of the distance, those further from where it was.
const GAP: f32 = 0.12;
const BEHIND: f32 = 0.03;
const STAY: f32 = 0.5;
/// Confidence of a knee that begins to count for this, and that counts in full.
const KNEE_SEEN: [f32; 2] = [0.3, 0.6];
/// A foot that rests on the floor is held where it is until it is seen this far away, m, and then
/// follows at this distance. The faster it moves and the higher it is, the less it is held.
const HOLD: f32 = 0.01;
/// Time constant for showing a change of branch, s.
const BLEND: f32 = 0.12;
/// Fastest knees and ankles, m/s: when they rest in the picture, and how much more per m/s seen.
const PACE: f32 = 0.4;
const PACE_SEEN: f32 = 1.5;
/// Share of the hips' measured turn to believe.
const SHRINK: f32 = 0.5;
const ITERS: usize = 3;

/// Heading of a level direction, degrees.
fn yaw(v: V3) -> f32 {
    v[0].atan2(v[2]).to_degrees()
}
/// What is left of an angle beyond `dead`.
fn beyond(a: f32, dead: f32) -> f32 {
    let a = (a + 180.0).rem_euclid(360.0) - 180.0;
    a.signum() * (a.abs() - dead).max(0.0)
}

/// The turn of a line whose left and right may be mistaken for each other. Beyond 60 degrees it
/// becomes smaller, to 0 at 90, so that nothing jumps where one reading changes to the other.
fn fold(a: f32) -> f32 {
    let a = (a + 90.0).rem_euclid(180.0) - 90.0;
    a.signum() * a.abs().min(2.0 * (90.0 - a.abs()))
}
/// Where a line from left to right looks, degrees.
fn front(l: V3, r: V3) -> f32 {
    yaw([l[2] - r[2], 0.0, r[0] - l[0]])
}
/// Where shoulders look that are equally high, give or take `sd` m, seen along `rays` at the depth
/// `z`. The closer the camera is to their height, the more `guess` counts, degrees.
fn shoulder_line(rays: [V3; 2], z: f32, sd: f32, width: f32, guess: f32) -> f32 {
    let [l, r] = rays.map(|r| mul(r, 1.0 / r[2]));
    let slope = 0.5 * (l[1] + r[1]);
    let (a, b) = (sd.powi(-2), (TURN * width).powi(-2));
    // How much further away the right one is.
    let far = (slope * z * (l[1] - r[1]) * a - width * guess.to_radians().sin() * b)
        / (slope * slope * a + b);
    let to = front(mul(l, z - 0.5 * far), mul(r, z + 0.5 * far));
    // Much narrower than shoulders are: one of them is hidden and was put next to the other.
    let span = (l[0] - r[0]).hypot((l[1] - r[1]) / slope.abs().max(0.1)) * z / width;
    guess + (span / 0.7).min(1.0) * fold(to - guess)
}

/// Points on the ray at distance `l` from `p`; the nearest point if the ray passes further away.
fn sphere(p: V3, l: f32, ray: V3) -> [V3; 2] {
    let u = mul(ray, 1.0 / norm(ray));
    let (m, d2) = (dot(p, u), dot(p, p));
    let h = (l * l - (d2 - m * m)).max(0.0).sqrt();
    [mul(u, m - h), mul(u, m + h)]
}

/// Normal equations over N unknowns.
struct Rows<const N: usize> {
    a: [[f32; N]; N],
    g: [f32; N],
}
impl<const N: usize> Rows<N> {
    fn new() -> Self {
        Self {
            a: [[0.0; N]; N],
            g: [0.0; N],
        }
    }
    /// `j`: (point, derivative by its position). Only the lower triangle is filled.
    fn add(&mut self, j: &[(usize, V3)], r: f32, w: f32) {
        for &(p, jp) in j {
            for c in 0..3 {
                if jp[c] == 0.0 {
                    continue;
                }
                let row = 3 * p + c;
                self.g[row] += w * r * jp[c];
                for &(q, jq) in j {
                    for d in 0..3 {
                        let col = 3 * q + d;
                        if col <= row {
                            self.a[row][col] += w * jp[c] * jq[d];
                        }
                    }
                }
            }
        }
    }
    /// Cholesky; adds the step (at most 0.3 m per point) to x. The prior keeps it positive definite.
    fn step(mut self, x: &mut [V3]) {
        let (a, b) = (&mut self.a, &mut self.g);
        for i in 0..N {
            for j in 0..=i {
                let mut s = a[i][j];
                for k in 0..j {
                    s -= a[i][k] * a[j][k];
                }
                a[i][j] = if i == j {
                    s.max(1e-6).sqrt()
                } else {
                    s / a[j][j]
                };
            }
            for k in 0..i {
                b[i] -= a[i][k] * b[k];
            }
            b[i] /= a[i][i];
        }
        for i in (0..N).rev() {
            for k in i + 1..N {
                b[i] -= a[k][i] * b[k];
            }
            b[i] /= a[i][i];
        }
        for (i, x) in x.iter_mut().enumerate() {
            let d = [b[3 * i], b[3 * i + 1], b[3 * i + 2]];
            *x = sub(*x, mul(d, (0.3 / norm(d).max(1e-9)).min(1.0)));
        }
    }
}

/// What calibration and HMD know about a frame. Camera space is x right, y down, z forward.
#[derive(Clone, Copy)]
pub struct Anchor {
    pub hmd: V3,
    /// Where the HMD faces, if the driver says so.
    pub face: Option<V3>,
    /// Left and right controller, if tracked.
    pub hands: [Option<V3>; 2],
    /// Straight up.
    pub up: V3,
    /// Height of the camera above the floor.
    pub height: f32,
}

/// Works in a level space with its origin at the camera: x right, y up, z away.
pub struct Solver {
    shape: Shape,
    /// Axes of that space in camera coordinates.
    q: [V3; 3],
    /// Shoulders to ankles, COCO order from keypoint 5 on.
    x: Option<[V3; 12]>,
    /// Toes and heel relative to the ankle.
    feet: [Option<[V3; 3]>; 2],
    /// Where the feet point, on average; level, about 1 long. Towards the camera at first.
    heading: V3,
    /// Turn of hips and chest relative to that, degrees.
    turn: [f32; 2],
    /// For how long a leg has looked like it is in the wrong branch.
    doubt: [f32; 2],
    /// Where each foot usually stands: in front of its hip and to the right of it, m.
    place: [Option<[f32; 2]>; 2],
    /// Where each foot points, degrees, and how far its toes are down.
    stance: Option<[[f32; 2]; 2]>,
    /// How much the hips are raised, m.
    rise: f32,
    /// Velocity of the ankles across the picture, m/s, averaged so that noise cancels out.
    drift: [[f32; 2]; 2],
    /// Smoothed velocity of the HMD.
    vel: V3,
    hmd: Option<V3>,
    /// Knee and ankle offsets that hide a change of branch; they decay.
    fade: [[V3; 2]; 2],
    /// Knees and ankles as last given out.
    given: Option<[V3; 4]>,
    /// Where the ankles were last shown.
    held: [Option<V3>; 2],
    gates: [Gate; 23],
    smooth: [[OneEuro; 2]; 23],
    /// Previous picture coordinates, and speed across the picture in m/s.
    uv: Option<[[f32; 2]; 23]>,
    speed: [f32; 23],
}

/// What the height of a knee says about its foot needs this.
#[derive(Clone, Copy)]
struct Knee {
    ray: V3,
    was: V3,
    /// From 0 to 1.
    seen: f32,
}

struct Obs<'a> {
    ray: &'a [V3],
    uv: &'a [[f32; 2]],
    trust: &'a [f32],
    /// Uncertainty of the predicted depth, m.
    sd: &'a [f32],
    /// Focal length, pixels.
    f: f32,
}

impl Solver {
    pub fn new(shape: Shape) -> Self {
        Self {
            shape,
            q: [[0.0; 3]; 3],
            x: None,
            feet: [None; 2],
            heading: [0.0, 0.0, -1.0],
            turn: [0.0; 2],
            doubt: [0.0; 2],
            place: [None; 2],
            stance: None,
            rise: 0.0,
            drift: [[0.0; 2]; 2],
            vel: [0.0; 3],
            hmd: None,
            fade: [[[0.0; 3]; 2]; 2],
            given: None,
            held: [None; 2],
            gates: [Gate::default(); 23],
            smooth: [[OneEuro::new(MIN_CUTOFF, BETA); 2]; 23],
            uv: None,
            speed: [0.0; 23],
        }
    }

    /// Where hips, chest, left and right foot point, in camera space.
    pub fn facing(&self) -> [V3; 4] {
        let to = yaw(self.heading);
        let [hips, chest] = self.turn.map(|t| [to + t, 0.0]);
        let [left, right] = self.stance.unwrap_or([hips; 2]);
        [hips, chest, left, right].map(|[to, down]| {
            let ((s, c), (ds, dc)) = (to.to_radians().sin_cos(), down.to_radians().sin_cos());
            self.cam([s * dc, -ds, c * dc])
        })
    }
    fn cam(&self, p: V3) -> V3 {
        std::array::from_fn(|c| (0..3).map(|a| self.q[a][c] * p[a]).sum())
    }
    fn cam_axis(&self, i: usize) -> V3 {
        [self.q[0][i], self.q[1][i], self.q[2][i]]
    }
    fn points<const N: usize>(&self, n: &mut Rows<N>, x: &[V3], pred: &[V3], o: &Obs) {
        let ax = [self.cam_axis(0), self.cam_axis(1), self.cam_axis(2)];
        for i in 0..x.len() {
            let u = mul(o.ray[i], 1.0 / norm(o.ray[i]));
            n.add(&[(i, u)], dot(sub(x[i], pred[i]), u), o.sd[i].powi(-2));
            let q = ax.map(|a| dot(a, x[i]));
            let e = [q[0] / q[2] - o.uv[i][0], q[1] / q[2] - o.uv[i][1]];
            let sg = PX / o.f / o.trust[i];
            let w = sg.powi(-2);
            for k in 0..2 {
                n.add(
                    &[(i, mul(sub(ax[k], mul(ax[2], q[k] / q[2])), 1.0 / q[2]))],
                    e[k],
                    w,
                );
            }
        }
    }
    fn bone<const N: usize>(&self, n: &mut Rows<N>, x: &[V3], i: usize, j: usize, len: f32) {
        let d = sub(x[i], x[j]);
        let l = norm(d).max(1e-3);
        let u = mul(d, 1.0 / l);
        let r = l - len;
        let ends = [(j, mul(u, -1.0)), (i, u)];
        // Upper arms: the depth of an elbow is uncertain and must not pull the torso along.
        let arm = N == 36 && matches!((i, j), (0, 2) | (1, 3));
        n.add(&ends[..if arm { 1 } else { 2 }], r, BONE.powi(-2));
    }
    fn ground<const N: usize>(&self, n: &mut Rows<N>, i: usize, y: f32, speed: f32) {
        let sq = |v: f32| v * v;
        let mut w = FLOOR.powi(-2) / sq(1.0 + sq(speed / FLOOR_SPEED))
            * sq((1.0 - sq(y / FLOOR_WIDTH)).max(0.0));
        if y < 0.0 {
            w = BELOW.powi(-2);
        }
        n.add(&[(i, [0.0, 1.0, 0.0])], y, w);
    }
    /// How far towards the camera an ankle that would stand at `stand` has to come for the shin to
    /// reach the knee. `ahead` is where the body faces.
    fn gap(&self, hip: V3, knee: Knee, stand: V3, ahead: V3, h: f32) -> f32 {
        let at = sphere(hip, self.shape.thigh * h, knee.ray);
        let off = at.map(|k| norm(sub(k, knee.was)));
        let cost = [0, 1].map(|i| {
            let reach = norm(stand) - norm(sphere(at[i], self.shape.shin * h, stand)[1]);
            let behind = dot(ahead, sub(mul(add(hip, stand), 0.5), at[i]));
            reach.max(0.0) + (behind - BEHIND).max(0.0) + STAY * (off[i] - off[0].min(off[1]))
        });
        cost[0].min(cost[1])
    }
    /// Where on their rays the ankles are; `floor` is the height of a standing one.
    fn lift(
        &mut self,
        hips: [V3; 2],
        knees: [Knee; 2],
        rays: [V3; 2],
        floor: f32,
        h: f32,
        dt: f32,
    ) -> [V3; 2] {
        let ahead = mul(self.heading, 1.0 / norm(self.heading).max(0.3));
        let right = [ahead[2], 0.0, -ahead[0]];
        let rays = rays.map(|r| mul(r, 1.0 / norm(r)));
        let stand = rays.map(|r| mul(r, floor / r[1].min(-0.05)));
        // How much further away than usual they would stand.
        let mut back: [f32; 2] = std::array::from_fn(|i| {
            let d = sub(stand[i], hips[i]);
            let [a, b] = self.place[i].unwrap_or([dot(d, ahead), dot(d, right)]);
            d[2] - (a * ahead[2] + b * right[2])
        });
        // One foot is on the floor.
        let both = back[0].min(back[1]).max(0.0);
        back = back.map(|b| b - both);
        // The same for what the shins lack, which also removes what is wrong with both legs.
        let gap: [f32; 2] =
            std::array::from_fn(|i| self.gap(hips[i], knees[i], stand[i], ahead, h));
        let gap = gap.map(|g| g - gap[0].min(gap[1]));
        std::array::from_fn(|i| {
            let d = sub(stand[i], hips[i]);
            let up = (back[i] - PLANTED).max(0.0);
            let now = [dot(d, ahead), dot(d, right)].map(|v| v.clamp(-0.4, 0.4));
            let old = self.place[i].unwrap_or(now);
            let rest = 1.0 / (1.0 + (self.drift[i][0].hypot(self.drift[i][1]) / REST).powi(4));
            let a = (dt * (rest / PLACE + 1.0 / PLACE_AWAY)).min(1.0);
            self.place[i] = Some([0, 1].map(|k| old[k] + a * (now[k] - old[k])));
            let r = rays[i];
            // Per m towards the camera: height won, and distance beyond what lifting takes.
            let (high, near) = (-r[1], r[2] - LIFT_FORWARD * r[1] * ahead[2]);
            let along = (up / near.max(0.3)).min(LIFT_MAX / high.max(0.05));
            let gap = knees[i].seen * (2.0 * (gap[i] - GAP)).min(gap[i]).max(0.0);
            sub(
                stand[i],
                mul(r, along.max(gap.min(LIFT_MAX / high.max(0.05)))),
            )
        })
    }

    /// Camera-space joints. `k` holds x/z, y/z and confidence of each keypoint as an ideal camera
    /// with focal length `f` (pixels) sees it, `h` is the stature.
    pub fn step(&mut self, k: &[V3; 23], at: &Anchor, h: f32, f: f32, dt: f32) -> [Option<V3>; 23] {
        let (mut k, dt) = (*k, dt.clamp(1e-3, 0.2));
        let shape = self.shape;
        if k[11][2].max(k[12][2]) <= THR {
            *self = Self::new(self.shape);
            return [None; 23];
        }
        let away = sub([0.0, 0.0, 1.0], mul(at.up, at.up[2]));
        let away = mul(away, 1.0 / norm(away).max(1e-3));
        self.q = [cross(at.up, away).map(|v| -v), at.up, away];
        let hmd = self.q.map(|a| dot(a, at.hmd));
        let fl = -at.height;
        let duck = (EYES * h - (hmd[1] - fl)).max(0.0);
        let down = at.face.map_or(0.0, |f| -dot(self.q[1], f)).max(0.0);
        let rng = self.x.map_or(2.0, |x| x[6][2]);
        for (g, k) in self.gates.iter_mut().zip(&mut k) {
            *k = g.update(*k, dt, 8.0 / rng, 0.04 / rng);
        }
        let trust = k.map(|k| {
            if k[2] > THR {
                ((k[2] - 0.3) / 0.4).clamp(0.3, 1.0)
            } else {
                0.05
            }
        });
        // Pixels are smoothed here, as metres at 2 m, before any geometry.
        let uv: [[f32; 2]; 23] = std::array::from_fn(|i| {
            std::array::from_fn(|a| {
                self.smooth[i][a].update(k[i][a] * 2.0, dt, trust[i].max(0.3)) / 2.0
            })
        });
        let ray = uv.map(|p| {
            std::array::from_fn(|r| self.q[r][0] * p[0] + self.q[r][1] * p[1] + self.q[r][2])
        });
        if let Some(p) = self.uv {
            for (i, d) in self.drift.iter_mut().enumerate() {
                for (a, d) in d.iter_mut().enumerate() {
                    let v = (uv[i + 15][a] - p[i + 15][a]) * rng / dt;
                    *d += (dt / REST_TIME).min(1.0) * (v - *d);
                }
            }
            for i in 0..23 {
                let v = (uv[i][0] - p[i][0]).hypot(uv[i][1] - p[i][1]) * rng / dt;
                self.speed[i] += (dt / 0.06).min(1.0) * (v - self.speed[i]);
            }
        }
        self.uv = Some(uv);
        let mut sd = [0.3f32; 12];
        let step = (dt * FRAME).sqrt();
        let grow = |sp: f32| step * (DEPTH_STILL + DEPTH_MOVE * sp);
        let pred: [V3; 12] = match (self.x, self.hmd) {
            (Some(mut x), Some(before)) => {
                // The body follows the HMD, up and down less so the lower it is.
                let d = sub(hmd, before);
                for (j, g, down) in [(0, 1.0, 1.0), (6, 0.9, 0.7), (8, 0.4, 0.2)] {
                    for x in &mut x[j..j + 2] {
                        *x = add(*x, [g * d[0], down * d[1], g * d[2]]);
                    }
                }
                sd = std::array::from_fn(|i| grow(self.speed[i + 5]));
                let v = mul(sub(hmd, before), 1.0 / dt);
                self.vel = add(self.vel, mul(sub(v, self.vel), (dt / 0.2).min(1.0)));
                x
            }
            _ => std::array::from_fn(|i| mul(ray[i + 5], (hmd[2] + NECK_BACK) / ray[i + 5][2])),
        };
        self.hmd = Some(hmd);
        // The rays to shoulders and hips meet the reach of neck and torso twice. Of someone who
        // faces the camera, the nearer place is in front of and above the right one.
        let mut pred = pred;
        if self.heading[2] < -0.3 {
            let mid = |x: &[V3; 12], i: usize| mul(add(x[i], x[i + 1]), 0.5);
            for (i, len) in [(0, shape.head * h), (6, shape.torso * h)] {
                let from = if i == 0 { hmd } else { mid(&pred, 0) };
                let to = mul(add(ray[i + 5], ray[i + 6]), 0.5);
                // Seen from below, an upright torso is at the nearer place, this much before the
                // further one. Leaning forward lowers the HMD and takes the hips to the further one.
                let below = if i == 6 { to[1].max(0.0) } else { 0.0 };
                let straight = (1.0 - duck / BOW).max(0.0);
                let upright = straight * 2.0 * len * below / (1.0 + below * below);
                let off = sphere(from, len, to)[1][2] - upright - mid(&pred, i)[2];
                if off > ASTRAY {
                    for j in i..i + 2 {
                        pred[j] = add(pred[j], mul(ray[j + 5], off / ray[j + 5][2]));
                        sd[j] = sd[j].max(0.1);
                    }
                }
            }
        }
        // A knee may be in two places. It starts where the leg can stand and does not bend backwards.
        if self.x.is_none() {
            let ahead = mul(self.heading, 1.0 / norm(self.heading).max(0.3));
            for i in 0..2 {
                let (hip, r) = (pred[i + 6], ray[i + 15]);
                let stand = mul(r, (fl + shape.ankle * h) / r[1].min(-0.05 * norm(r)));
                let cost = |k: &V3| {
                    let behind = dot(ahead, sub(mul(add(hip, stand), 0.5), *k));
                    (norm(sub(*k, stand)) - shape.shin * h).abs() + (behind - BEHIND).max(0.0)
                };
                let [a, b] = sphere(hip, shape.thigh * h, ray[i + 13]);
                pred[i + 8] = if cost(&a) < cost(&b) { a } else { b };
            }
        }
        let (mut x, mut pred) = (pred, pred);
        let knees = [0, 1].map(|i| Knee {
            ray: ray[i + 13],
            was: x[i + 8],
            seen: ((k[i + 13][2] - KNEE_SEEN[0]) / (KNEE_SEEN[1] - KNEE_SEEN[0])).clamp(0.0, 1.0),
        });
        let ankles = [ray[15], ray[16]];
        let feet = self.lift([x[6], x[7]], knees, ankles, fl + shape.ankle * h, h, dt);
        for i in 0..2 {
            let r = ray[i + 15];
            let shallow = (1.0 + r[1] / norm(r) / SHALLOW).clamp(0.0, 1.0);
            let high = (feet[i][1] - fl - shape.ankle * h).max(0.0);
            sd[i + 10] = FOOT_SD.hypot(LIFTED * shallow * high);
            pred[i + 10] = feet[i];
            x[i + 10] = feet[i];
        }
        // Controllers give the true depth of the hands, and with it that of the elbows.
        for (i, hand) in at.hands.iter().enumerate() {
            let Some(p) = hand.map(|p| self.q.map(|a| dot(a, p))) else {
                continue;
            };
            let seen = mul(ray[i + 9], p[2] / ray[i + 9][2]);
            if k[i + 9][2] > THR && norm(sub(p, seen)) < HAND_OFF {
                (x[i + 4], pred[i + 4], sd[i + 4]) = (seen, seen, HAND);
                sd[i + 2] = sd[i + 2].max(ELBOW * step / FRAME);
            }
        }
        for pass in 0..2 {
            let obs = Obs {
                ray: &ray[5..17],
                uv: &uv[5..17],
                trust: &trust[5..17],
                sd: &sd,
                f,
            };
            for _ in 0..if self.x.is_some() { ITERS } else { 15 } {
                let mut n = Rows::<36>::new();
                self.points(&mut n, &x, &pred, &obs);
                for (i, j, l) in shape.bones() {
                    self.bone(&mut n, &x, i, j, l * h);
                }
                let (sh, hp) = ((x[0][2] + x[1][2]) / 2.0, (x[6][2] + x[7][2]) / 2.0);
                let (p, m) = ([0.0, 0.0, 0.5], [0.0, 0.0, -0.5]);
                let back = -(NECK_BACK + NECK_DOWN * down) * self.heading[2];
                n.add(&[(0, p), (1, p)], sh - hmd[2] - back, NECK.powi(-2));
                n.add(
                    &[(0, m), (1, m), (6, p), (7, p)],
                    hp - sh,
                    (LEAN + LEAN_DUCK * duck).powi(-2),
                );
                let d = sub(mul(add(x[0], x[1]), 0.5), hmd);
                let l = norm(d).max(1e-3);
                let u = mul(d, 0.5 / l);
                n.add(&[(0, u), (1, u)], l - shape.head * h, BONE.powi(-2));
                let z = |v: f32| [0.0, 0.0, v];
                for (l, r, width) in [(0, 1, shape.shoulders * h), (6, 7, shape.hips * h)] {
                    n.add(
                        &[(r, z(1.0)), (l, z(-1.0))],
                        x[r][2] - x[l][2] + self.heading[0] * width,
                        (TURN * width).powi(-2),
                    );
                }
                let y = |v: f32| [0.0, v, 0.0];
                n.add(
                    &[(6, y(1.0)), (7, y(-1.0))],
                    x[6][1] - x[7][1],
                    LEVEL.powi(-2),
                );
                n.add(
                    &[(7, z(1.0)), (6, z(-1.0)), (1, z(-0.52)), (0, z(0.52))],
                    x[7][2] - x[6][2] - 0.52 * (x[1][2] - x[0][2]),
                    TWIST.powi(-2),
                );
                let r = [x[7][0] - x[6][0], 0.0, SHRINK * (x[7][2] - x[6][2])];
                let len = r[0].hypot(r[2]);
                for (hip, kn, an) in [(6, 8, 10), (7, 9, 11)] {
                    let y = x[an][1] - fl - shape.ankle * h;
                    if y < 0.0 {
                        self.ground(&mut n, an, y, 0.0);
                    }
                    if len > 0.03 {
                        let v = [-r[2] / len, 0.0, r[0] / len];
                        let b = dot(v, sub(x[kn], mul(add(x[hip], x[an]), 0.5))) - KNEE_MIN;
                        if b < 0.0 {
                            n.add(
                                &[(kn, v), (hip, mul(v, -0.5)), (an, mul(v, -0.5))],
                                b,
                                KNEE.powi(-2),
                            );
                        }
                    }
                }
                n.step(&mut x);
            }
            if pass == 1 {
                break;
            }
            // A raised knee and a leg stretched out behind look the same. Hips hardly extend, so
            // when the solution drifts there, restart that leg from the other intersection.
            let r = [x[7][0] - x[6][0], 0.0, SHRINK * (x[7][2] - x[6][2])];
            let len = r[0].hypot(r[2]);
            if len < 0.03 {
                break;
            }
            let v = [-r[2] / len, 0.0, r[0] / len];
            let mut again = false;
            for (hip, kn, an) in [(6, 8, 10), (7, 9, 11)] {
                let side = hip - 6;
                let far = |a: &V3, b: &V3| dot(v, *a).total_cmp(&dot(v, *b));
                // A trailing leg is normal while walking forward.
                let ext = EXT + EXT_V * dot(v, self.vel).max(0.0);
                let ry = ray[an + 5];
                // Could this leg be standing on the floor? Then it is.
                let g = mul(ry, (fl + shape.ankle * h) / ry[1].min(-0.05));
                let stand = if norm(sub(x[hip], g)) > REACH * (shape.thigh + shape.shin) * h {
                    None
                } else {
                    sphere(x[hip], shape.thigh * h, ray[kn + 5])
                        .into_iter()
                        .map(|k| (k, (norm(sub(k, g)) - shape.shin * h).abs()))
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                };
                let (k, a, wait) = match stand {
                    None if dot(v, sub(x[hip], x[kn])) > ext => {
                        let k = sphere(x[hip], shape.thigh * h, ray[kn + 5])
                            .into_iter()
                            .max_by(far)
                            .unwrap();
                        (
                            k,
                            sphere(k, shape.shin * h, ry)
                                .into_iter()
                                .min_by(far)
                                .unwrap(),
                            0.0,
                        )
                    }
                    _ => {
                        self.doubt[side] = 0.0;
                        continue;
                    }
                };
                if dot(v, sub(k, x[kn])).abs().max(norm(sub(a, x[an]))) < 0.08 {
                    self.doubt[side] = 0.0;
                    continue;
                }
                self.doubt[side] += dt;
                if self.doubt[side] < wait {
                    continue;
                }
                self.doubt[side] = 0.0;
                if cfg!(test) && std::env::var_os("FBT_LOG").is_some() {
                    eprintln!("SW {side} jump {:.2}", norm(sub(k, x[kn])));
                }
                self.fade[side] = [
                    add(self.fade[side][0], sub(x[kn], k)),
                    add(self.fade[side][1], sub(x[an], a)),
                ];
                (x[kn], x[an], pred[kn], pred[an]) = (k, a, k, a);
                (sd[kn], sd[an]) = (BRANCH_SD, BRANCH_SD);
                again = true;
            }
            if !again {
                break;
            }
        }
        self.x = Some(x);
        let mut out = [[0.0; 3]; 23];
        let mut seen = [None; 2];
        let was = yaw(self.heading) + self.turn[0];
        for (i, back) in [0.0, 0.02, 0.02, 0.1, 0.1].into_iter().enumerate() {
            out[i] = mul(ray[i], (hmd[2] + back) / ray[i][2]);
        }
        out[5..17].copy_from_slice(&x);
        let thigh = [0, 1].map(|i| {
            let d = sub(x[i + 8], x[i + 6]);
            [d[0], 0.0, d[2]]
        });
        // As level as the less level one: raising a knee is not sitting.
        let level = norm(thigh[0]).min(norm(thigh[1])) / (shape.thigh * h);
        let seated = ((level - SEATED[0]) / (SEATED[1] - SEATED[0])).clamp(0.0, 1.0);
        let along = add(thigh[0], thigh[1]);
        let len = norm(along);
        if len > shape.thigh * h {
            let a = seated * (dt / HEADING_TIME).min(1.0);
            let to = mul(along, 1.0 / len);
            self.heading = add(self.heading, mul(sub(to, self.heading), a));
        }
        // Where the hips face; which of them is on the left is beyond doubt.
        let facing = [x[6][2] - x[7][2], 0.0, x[7][0] - x[6][0]];
        for (side, (an, b)) in [(15, 17), (16, 20)].into_iter().enumerate() {
            let sp = [self.speed[b], self.speed[b + 1], self.speed[b + 2]];
            let (a, first) = (x[an - 5], self.feet[side].is_none());
            let rel = self.feet[side].unwrap_or_else(|| {
                std::array::from_fn(|i| sub(mul(ray[b + i], a[2] / ray[b + i][2]), a))
            });
            // Seen from low down, a foot also fits its picture when turned around. If it points
            // behind the body, but would not when lying on the floor, it lies on the floor.
            let flat: [V3; 3] = std::array::from_fn(|i| {
                let r = ray[b + i];
                sub(mul(r, (fl + FOOT_H[i] * h) / r[1].min(-0.05)), a)
            });
            let astray = a[1] / norm(a) > -SHALLOW
                && a[1] - fl < (shape.ankle + 0.02) * h
                && flat.iter().all(|p| norm(*p) < 0.3)
                && dot(sub(rel[0], rel[2]), facing) < 0.0
                && dot(sub(flat[0], flat[2]), facing) > 0.0;
            let rel = if astray { flat } else { rel };
            let sd = if first || astray {
                [0.3; 3]
            } else {
                sp.map(grow)
            };
            let pred = rel.map(|r| add(a, r));
            let mut y = pred;
            let obs = Obs {
                ray: &ray[b..b + 3],
                uv: &uv[b..b + 3],
                trust: &trust[b..b + 3],
                sd: &sd,
                f,
            };
            for _ in 0..ITERS {
                let mut n = Rows::<9>::new();
                self.points(&mut n, &y, &pred, &obs);
                for (i, j, l) in FOOT {
                    self.bone(&mut n, &y, i, j, l * h);
                }
                for i in 0..3 {
                    let d = sub(y[i], a);
                    let l = norm(d).max(1e-3);
                    n.add(
                        &[(i, mul(d, 1.0 / l))],
                        l - FOOT_ANKLE[i] * h,
                        BONE.powi(-2),
                    );
                    self.ground(&mut n, i, y[i][1] - fl - FOOT_H[i] * h, sp[i]);
                }
                n.step(&mut y);
            }
            self.feet[side] = Some(y.map(|p| sub(p, a)));
            let d = sub(mul(add(y[0], y[1]), 0.5), y[2]);
            let len = d[0].hypot(d[2]);
            seen[side] = (len > 0.05).then(|| yaw(d));
            if y.iter().all(|p| p[1] - fl < FLAT) && len > 0.05 {
                let to = [d[0] / len, 0.0, d[2] / len];
                // Half the rate for each foot.
                let a = 0.5 * (1.0 - seated) * (dt / HEADING_TIME).min(1.0);
                self.heading = add(self.heading, mul(sub(to, self.heading), a));
            }
            out[b..b + 3].copy_from_slice(&y);
        }
        let to = yaw(self.heading);
        let mut chest = beyond(fold(front(x[0], x[1]) - to), DEAD);
        if let Some(f) = at.face {
            let look = yaw(self.q.map(|a| dot(a, f)));
            chest = 0.5 * (chest + beyond(look - to, LOOK));
        }
        let width = shape.shoulders * h;
        let spine = sub(add(x[0], x[1]), add(x[6], x[7]));
        // How far it leans to the side of the chest, as a share of its length.
        let (sin, cos) = (to + chest).to_radians().sin_cos();
        let aside = (spine[0] * cos - spine[2] * sin) / norm(spine).max(1e-3);
        // From an arm that hangs to one held out.
        let arm =
            |i: usize| ((x[i + 2][1] - x[i][1]) / (shape.upper_arm * h) + 0.7).clamp(0.0, 1.0);
        let sure = ((k[5][2].min(k[6][2]) - 0.3) / 0.4).clamp(0.05, 1.0);
        let sd = SHOULDERS
            .hypot(SHRUG * arm(0).max(arm(1)))
            .hypot(LEANING * width * aside)
            / sure;
        let depth = 0.5 * (x[0][2] + x[1][2]);
        chest = shoulder_line([ray[5], ray[6]], depth, sd, width, to + chest) - to;
        chest = beyond(chest, 0.0);
        let hips = chest * (HIPS_FOLLOW[0] + seated * (HIPS_FOLLOW[1] - HIPS_FOLLOW[0]));
        for (t, new) in self.turn.iter_mut().zip([hips, chest]) {
            *t += (dt / TURN_TIME).min(1.0) * beyond(new - *t, 0.0);
        }
        let hips = yaw(self.heading) + self.turn[0];
        let mut stance = self.stance.unwrap_or([[hips, 0.0]; 2]);
        for (side, [to, down]) in stance.iter_mut().enumerate() {
            let (kn, an) = (x[side + 8], x[side + 10]);
            let up = ((an[1] - fl - shape.ankle * h) / RAISED).max(0.0);
            let air = up * up / (1.0 + up * up);
            *to += air * beyond(hips - was, 0.0);
            if let Some(seen) = seen[side] {
                let share = AIR + (1.0 - AIR) * (1.0 - air);
                let rate = if self.stance.is_some() {
                    share * dt / STANCE_TIME
                } else {
                    1.0
                };
                *to += rate.min(1.0) * beyond(seen - *to, 0.0);
            }
            let (s, c) = to.to_radians().sin_cos();
            let shin = sub(kn, an);
            let lean = (shin[0] * s + shin[2] * c)
                .atan2(shin[1].max(0.05))
                .to_degrees();
            *down += (dt / TURN_TIME).min(1.0) * (air * lean.clamp(-40.0, 60.0) - *down);
        }
        self.stance = Some(stance);
        let (mut short, mut sum) = (0.0, 0.0);
        for (hip, kn, an) in [(6, 8, 10), (7, 9, 11)] {
            let (a, b) = (sub(x[hip], x[kn]), sub(x[kn], x[an]));
            let (la, lb) = (shape.thigh * h, shape.shin * h);
            let cos = dot(a, b) / (norm(a) * norm(b)).max(1e-3);
            let d = norm(sub(x[hip], x[an])).max(1e-3);
            let miss = (la * la + lb * lb + 2.0 * la * lb * cos).max(0.0).sqrt() - d;
            // Upright legs with the foot on the floor count.
            let upright = (((x[hip][1] - x[an][1]) / d - 0.85) / 0.1).clamp(0.0, 1.0);
            let raised = (x[an][1] - fl - shape.ankle * h) / RAISED;
            let w = upright * (1.0 - raised).clamp(0.0, 1.0);
            (short, sum) = (short + w * miss, sum + w);
        }
        let short = short / sum.max(1.0);
        self.rise += (dt / RISE_TIME).min(1.0) * (short.clamp(0.0, RISE) - self.rise);
        for (j, share) in [(11, 1.0), (12, 1.0), (13, 0.5), (14, 0.5)] {
            out[j][1] += share * self.rise;
        }
        // A change of branch reaches the output gradually.
        for side in 0..2 {
            for (n, js) in [(0, &[13][..]), (1, &[15, 17, 18, 19][..])] {
                let f = &mut self.fade[side][n];
                *f = mul(*f, (-dt / BLEND).exp());
                for j in js {
                    let j = if *j < 17 { j + side } else { j + 3 * side };
                    out[j] = add(out[j], *f);
                }
            }
        }
        // Legs move in space only as fast as they do in the picture, more or less.
        if let Some(given) = self.given {
            for (n, before) in given.into_iter().enumerate() {
                let j = 13 + n;
                let d = sub(out[j], before);
                let pace = PACE + norm(self.vel) + PACE_SEEN * trust[j] * self.speed[j];
                let over = 1.0 - (dt * pace / norm(d).max(1e-4)).min(1.0);
                let back = mul(d, -over);
                out[j] = add(out[j], back);
                if j > 14 {
                    let toe = 17 + 3 * (j - 15);
                    for p in &mut out[toe..toe + 3] {
                        *p = add(*p, back);
                    }
                }
            }
        }
        self.given = Some([out[13], out[14], out[15], out[16]]);
        // The held place follows as far as the foot leaves it by more than its share of HOLD.
        for side in 0..2 {
            let (an, toe) = (15 + side, 17 + 3 * side);
            let up = (out[an][1] - fl - shape.ankle * h).max(0.0) / RAISED;
            let fast = self.speed[an] / FLOOR_SPEED;
            let hold = HOLD / ((1.0 + up * up) * (1.0 + fast * fast));
            let d = sub(self.held[side].unwrap_or(out[an]), out[an]);
            let d = [d[0], 0.0, d[2]];
            let back = mul(d, (hold / norm(d).max(1e-6)).min(1.0));
            self.held[side] = Some(add(out[an], back));
            for p in [an, toe, toe + 1, toe + 2] {
                out[p] = add(out[p], back);
            }
        }
        std::array::from_fn(|i| (k[i][2] > THR * 0.7).then(|| self.cam(out[i])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: f32 = 1.7;

    /// Someone H tall who stands 2.5 m away and faces the camera, which is 1 m above the floor.
    /// y points up.
    fn person() -> [V3; 23] {
        let shape = Shape::default();
        let y = |v: f32| v - 1.0;
        let (sh, hip, z) = (shape.shoulders / 2.0 * H, shape.hips / 2.0 * H, 2.6);
        // The HMD in front of the shoulders.
        let head = ((shape.head * H).powi(2) - 0.13f32.powi(2)).sqrt();
        let ankle = shape.ankle * H;
        let knee = ankle + (shape.shin * H).hypot(-0.03);
        let hips = knee + shape.thigh * H;
        let top = hips + shape.torso * H;
        let mut p = [[0.0, y(top + head), 2.47]; 23];
        for (i, side) in [(0, 1.0), (1, -1.0)] {
            p[5 + i] = [side * sh, y(top), z];
            p[7 + i] = [side * sh, y(top - 0.186 * H), z];
            p[9 + i] = [side * sh, y(top - 0.332 * H), z];
            p[11 + i] = [side * hip, y(hips), z];
            p[13 + i] = [side * hip, y(knee), z - 0.03];
            p[15 + i] = [side * hip, y(ankle), z];
            let b = 17 + 3 * i;
            p[b] = [side * hip, y(0.02), z - 0.15];
            p[b + 1] = [side * (hip + 0.08), y(0.02), z - 0.13];
            p[b + 2] = [side * hip, y(0.03), z + 0.06];
        }
        p
    }

    /// To camera space and back.
    fn cam(p: V3) -> V3 {
        [p[0], -p[1], p[2]]
    }

    fn step(s: &mut Solver, p: &[V3; 23], hands: [Option<V3>; 2], dt: f32) -> [Option<V3>; 23] {
        let k = p.map(|p| [p[0] / p[2], -p[1] / p[2], 0.9]);
        let at = Anchor {
            hmd: cam(p[0]),
            face: None,
            hands,
            up: [0.0, -1.0, 0.0],
            height: 1.0,
        };
        s.step(&k, &at, H, 780.0, dt)
    }

    /// The left hand reaches out to the camera and is drawn back. Returns the largest error of that
    /// elbow and of the shoulders, m.
    fn reach(controller: bool) -> (f32, f32) {
        let mut s = Solver::new(Shape::default());
        let (mut elbow, mut torso) = (0f32, 0f32);
        for n in 0..300 {
            let a = 0.7 + 0.7 * (n as f32 * 0.04).sin();
            let mut p = person();
            let along = [0.0, -a.cos(), -a.sin()];
            p[7] = add(p[5], mul(along, 0.186 * H));
            p[9] = add(p[7], mul(along, 0.146 * H));
            let out = step(&mut s, &p, [controller.then(|| cam(p[9])), None], 0.022);
            if n > 60 {
                let off = |i: usize| norm(sub(out[i].unwrap(), cam(p[i])));
                elbow = elbow.max(off(7));
                torso = torso.max(off(5)).max(off(6)).max(off(11));
            }
        }
        (elbow, torso)
    }

    /// How long a wrong depth of the knee takes to shrink to a third, s, with pictures `dt` apart.
    fn settling(dt: f32) -> f32 {
        let mut s = Solver::new(Shape::default());
        let p = person();
        let depth = |s: &mut Solver| step(s, &p, [None; 2], dt)[13].unwrap()[2];
        let mut right = 0.0;
        for _ in 0..(4.0 / dt) as usize {
            right = depth(&mut s);
        }
        let x = s.x.as_mut().unwrap();
        x[8] = mul(x[8], 1.0 + 0.08 / x[8][2]);
        s.given = None;
        let first = (depth(&mut s) - right).abs();
        assert!(first > 0.04, "{first}");
        (1..)
            .find(|_| (depth(&mut s) - right).abs() < first / 3.0)
            .unwrap() as f32
            * dt
    }

    #[test]
    fn depth_settles_alike_at_any_rate() {
        let t = [0.004, 0.008, 0.012, 0.024].map(settling);
        eprintln!("{t:?}");
        assert!(t.iter().all(|v| (v / t[2] - 1.0).abs() < 0.25), "{t:?}");
    }

    #[test]
    fn shoulders_show_the_turn() {
        // Shoulders at 2 m, `below` the camera, turned by `turn`; the feet suggest 180 degrees.
        let look = |turn: f32, below: f32, swap: bool| {
            let (s, c) = (turn.to_radians().sin(), turn.to_radians().cos());
            let l = [-0.18 * c, -below, 2.0 + 0.18 * s];
            let r = [0.18 * c, -below, 2.0 - 0.18 * s];
            let rays = if swap { [r, l] } else { [l, r] };
            shoulder_line(rays, 2.0, SHOULDERS, 0.36, 180.0)
        };
        let off = |a: f32, b: f32| beyond(a - b, 0.0).abs();
        assert!(off(look(220.0, 0.8, false), 220.0) < 8.0);
        assert!(off(look(140.0, 0.8, false), 140.0) < 8.0);
        // As high as the camera, they show nothing.
        assert!(off(look(220.0, 0.0, false), 180.0) < 1.0);
        // Left and right mistaken for each other: no turning around.
        assert!(off(look(200.0, 0.8, true), 180.0) < 25.0);
    }

    /// From below the hips, a foot that goes up does not push the body away.
    #[test]
    fn low_camera() {
        let mut s = Solver::new(Shape::default());
        let mut p = person();
        p.iter_mut().for_each(|p| p[1] += 0.3);
        let (mut hips, mut foot) = (0f32, 0f32);
        for n in 0..400 {
            let up = 0.004 * (n as f32 - 200.0).clamp(0.0, 75.0);
            let mut q = p;
            // The thigh turns forward about the hip, and the shin hangs from the knee.
            let len = Shape::default().thigh * H;
            let bend = (1.0 - up / len).acos();
            for i in [13, 15, 17, 18, 19] {
                q[i] = add(q[i], [0.0, up, -len * bend.sin()]);
            }
            let k = q.map(|p| [p[0] / p[2], -p[1] / p[2], 0.9]);
            let at = Anchor {
                hmd: cam(q[0]),
                face: None,
                hands: [None; 2],
                up: [0.0, -1.0, 0.0],
                height: 0.7,
            };
            let out = s.step(&k, &at, H, 780.0, 0.01);
            if n > 100 {
                let off = |i: usize| norm(sub(out[i].unwrap(), cam(q[i])));
                hips = hips.max(off(11)).max(off(12));
                foot = foot.max(off(15));
            }
        }
        eprintln!("low camera: hips {hips}, foot {foot}");
        assert!(hips < 0.12 && foot < 0.4, "{hips} {foot}");
    }

    /// Someone sits, turned aside, below a high camera and raises a knee. The ankle moves along the
    /// line of sight then. The other foot rests, although its keypoints do not.
    #[test]
    fn seated() {
        let (shape, mut s) = (Shape::default(), Solver::new(Shape::default()));
        let (thigh, shin, floor) = (shape.thigh * H, shape.shin * H, -1.9);
        let ankle = floor + shape.ankle * H;
        let ahead = [0.7, 0.0, -0.7];
        let mut p = person();
        let sink = ankle + shin - p[11][1];
        for p in &mut p[..13] {
            *p = [
                0.7 * (p[0] + p[2] - 2.6),
                p[1] + sink,
                1.9 + 0.7 * (p[2] - 2.6 - p[0]),
            ];
        }
        let (mut raised, mut rest) = (0.0, vec![]);
        for n in 0..500 {
            let bend = (0.01 * (n as f32 - 350.0)).clamp(0.0, 0.6);
            for (side, bend) in [(0, 0.0), (1, bend)] {
                let up = [0.0, thigh * bend.sin(), 0.0];
                let knee = add(add(p[11 + side], mul(ahead, thigh * bend.cos() / 0.99)), up);
                let an = sub(knee, [0.004 * (n as f32 * 0.1).sin(), shin, 0.0]);
                (p[13 + side], p[15 + side]) = (knee, an);
                let b = 17 + 3 * side;
                for (p, far) in p[b..b + 3].iter_mut().zip([0.15, 0.13, -0.06]) {
                    *p = add(an, mul(ahead, far));
                    p[1] -= (shape.ankle - 0.012) * H;
                }
            }
            let k = p.map(|p| [p[0] / p[2], -p[1] / p[2], 0.9]);
            let at = Anchor {
                hmd: cam(p[0]),
                face: None,
                hands: [None; 2],
                up: [0.0, -1.0, 0.0],
                height: -floor,
            };
            let out = s.step(&k, &at, H, 780.0, 0.01);
            raised = -out[16].unwrap()[1] - ankle;
            if n > 250 {
                rest.push(cam(out[15].unwrap()));
            }
        }
        let true_height = p[16][1] - ankle;
        let moved = rest
            .iter()
            .map(|p| norm(sub(*p, rest[0])))
            .fold(0.0, f32::max);
        eprintln!("seated: raised {raised} of {true_height}, the other foot moved {moved}");
        assert!((raised - true_height).abs() < 0.06 && moved < 0.002);
    }

    #[test]
    fn mistaken_shoulders_do_not_turn_the_chest() {
        let turned = |swap: bool| {
            let mut s = Solver::new(Shape::default());
            let mut p = person();
            // Turned by 5 degrees, seen from 0.5 m above.
            for (i, side) in [(5, 1.0), (6, -1.0)] {
                p[i][2] += side * 0.087 * p[5][0].abs();
            }
            let up = 0.5 + p[5][1];
            p.iter_mut().for_each(|p| p[1] -= up);
            for n in 0..200 {
                if swap && n == 100 {
                    p.swap(5, 6);
                }
                let k = p.map(|p| [p[0] / p[2], -p[1] / p[2], 0.9]);
                let at = Anchor {
                    hmd: cam(p[0]),
                    face: Some([0.0, 0.0, -1.0]),
                    hands: [None; 2],
                    up: [0.0, -1.0, 0.0],
                    height: 1.0 + up,
                };
                s.step(&k, &at, H, 780.0, 0.01);
            }
            s.turn[1].abs()
        };
        let (right, wrong) = (turned(false), turned(true));
        eprintln!("chest: {right}, with shoulders swapped {wrong}");
        assert!(right < 15.0 && wrong < 30.0, "{right} {wrong}");
    }

    #[test]
    fn reaching_arm() {
        let (with, without) = (reach(true), reach(false));
        eprintln!("elbow, torso: with controller {with:?}, without {without:?}");
        assert!(with.0 < 0.08 && with.0 <= without.0);
        assert!(with.1.max(without.1) < 0.06);
    }
}
