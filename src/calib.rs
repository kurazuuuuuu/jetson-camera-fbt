//! Finds where the camera stands in SteamVR space, from the HMD's positions and the pixels at
//! which the camera saw the eyes. Neither uses the network's depth, so the result is good to
//! a few millimetres, and afterwards the HMD tells the true distance of the head in every frame.
use crate::solve::{norm, sub, V3};
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::time::{Duration, Instant};

type M3 = [[f64; 3]; 3];
type D3 = [f64; 3];

/// HMD movement between samples, metres.
const SAMPLE_STEP: f32 = 0.04;
const MIN_SAMPLES: usize = 40;
const MAX_SAMPLES: usize = 400;
/// Samples between attempts to solve, before and after the first solution.
const RETRY: usize = 10;
const IMPROVE: usize = 25;
/// Samples used per solve; solving happens between camera frames and must stay short.
const SOLVE: usize = 100;
/// A new solution replaces the old one if it leaves this share of its error on recent samples.
const CLEARLY_BETTER: f64 = 0.8;
/// Time from the HMD's pose to the camera frame showing it: candidates 0, 20, .. ms.
const LAGS: usize = 12;
const LAG_STEP: Duration = Duration::from_millis(20);
const HISTORY: Duration = Duration::from_millis(400);
/// The last packet is often older than the picture. For this long the HMD goes on as between the
/// last two, and by no more than AHEAD_MAX, m; it may have jumped. Packets that arrive in a bunch
/// count as sent PACKETS s apart.
const AHEAD: Duration = Duration::from_millis(20);
const AHEAD_MAX: f32 = 0.06;
const PACKETS: f32 = 0.005;
/// Longest gap between packets to look across.
const HOLE: Duration = Duration::from_millis(100);
/// Detection noise in units of the focal length (about 3 px), also the outlier threshold.
const NOISE: f64 = 0.004;
/// Worst accepted fit, same units.
const MAX_RMS: f64 = 0.02;
/// Accept once feet positions are this certain, metres (one sigma).
const GOOD: f64 = 0.015;
/// The camera was moved or the play space recentred if the head is off by this for DRIFT_TIME.
const DRIFT: f32 = 0.06;
const DRIFT_TIME: Duration = Duration::from_secs(3);
/// A solution from an earlier session is confirmed after fitting for PROVEN s, and dropped after
/// being off for UNFIT.
const PROVEN: f32 = 5.0;
const UNFIT: Duration = Duration::from_millis(700);
/// Smaller shifts, for example of a camera that was touched, show in the average over
/// SHIFT_TIME seconds.
const SHIFT: f32 = 0.018;
const SHIFT_TIME: f32 = 8.0;
/// Time constant for moving over to a new solution, seconds.
const BLEND: f32 = 0.5;

/// Maps SteamVR raw space (Unity axes: x right, y up, z forward) to camera space
/// (x right, y down, z forward).
#[derive(Clone, Copy, Debug)]
pub struct CamPose {
    /// Rotation vector and translation, for the right-handed space with z negated.
    w: D3,
    t: D3,
    pub lag: Duration,
    /// Reprojection error relative to the focal length.
    pub rms: f32,
    /// Uncertainty at the feet, metres.
    pub sigma: f32,
    /// HMD height while the person was upright, in SteamVR raw space.
    pub top: f32,
}

/// Height of an HMD above the floor as a share of stature.
const EYES: f32 = 0.935;

fn rot(w: D3) -> M3 {
    let a = dot(w, w).sqrt();
    let (s, c) = if a < 1e-9 {
        (1.0, 0.5)
    } else {
        (a.sin() / a, (1.0 - a.cos()) / (a * a))
    };
    let k = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]];
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let kk: f64 = (0..3).map(|n| k[i][n] * k[n][j]).sum();
            f64::from(i == j) + s * k[i][j] + c * kk
        })
    })
}

/// Rotation vector of a rotation matrix, by way of the quaternion.
fn log(r: M3) -> D3 {
    let q = [
        1.0 + r[0][0] + r[1][1] + r[2][2],
        1.0 + r[0][0] - r[1][1] - r[2][2],
        1.0 - r[0][0] + r[1][1] - r[2][2],
        1.0 - r[0][0] - r[1][1] + r[2][2],
    ];
    let m = (0..4).max_by(|a, b| q[*a].total_cmp(&q[*b])).unwrap_or(0);
    let (a, b, c) = (r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]);
    let (d, e, f) = (r[0][1] + r[1][0], r[0][2] + r[2][0], r[1][2] + r[2][1]);
    let v = match m {
        0 => [q[0], a, b, c],
        1 => [a, q[1], d, e],
        2 => [b, d, q[2], f],
        _ => [c, e, f, q[3]],
    };
    let s = if v[0] < 0.0 { -1.0 } else { 1.0 };
    let n = (v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
    let k = if n < 1e-12 {
        0.0
    } else {
        2.0 * n.atan2(v[0] * s) * s / n
    };
    [v[1] * k, v[2] * k, v[3] * k]
}

fn dot(a: D3, b: D3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn mul(a: M3, b: M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|n| a[i][n] * b[n][j]).sum()))
}

fn transpose(a: M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

fn apply(r: M3, t: D3, x: D3) -> D3 {
    std::array::from_fn(|i| dot(r[i], x) + t[i])
}

/// Unity axes to right-handed and back.
fn flip(p: V3) -> D3 {
    [p[0] as f64, p[1] as f64, -p[2] as f64]
}

impl CamPose {
    pub fn to_cam(&self, p: V3) -> V3 {
        apply(rot(self.w), self.t, flip(p)).map(|v| v as f32)
    }

    /// Maps many camera-space points; the matrix is built once.
    pub fn to_world(&self) -> impl Fn(V3) -> V3 {
        let (r, t) = (transpose(rot(self.w)), self.t);
        move |p| {
            let d = std::array::from_fn(|i| p[i] as f64 - t[i]);
            let x = apply(r, [0.0; 3], d);
            [x[0] as f32, x[1] as f32, -x[2] as f32]
        }
    }

    /// Straight up, in camera space.
    pub fn up(&self) -> V3 {
        transpose(rot(self.w))[1].map(|v| v as f32)
    }

    /// Downward tilt of the camera in degrees.
    pub fn pitch(&self) -> f32 {
        (-rot(self.w)[2][1]).clamp(-1.0, 1.0).asin().to_degrees() as f32
    }

    /// Height of the camera above the floor for a person `stature` metres tall. SteamVR's raw
    /// space has an arbitrary origin, so the floor is found from the HMD.
    pub fn height(&self, stature: f32) -> f32 {
        let y = -dot(transpose(rot(self.w))[1], self.t);
        y as f32 - (self.top - EYES * stature)
    }

    /// One line for a file.
    pub fn to_text(self) -> String {
        let v: Vec<_> = self.w.iter().chain(&self.t).map(f64::to_string).collect();
        let (lag, w) = (self.lag.as_secs_f64(), v.join(" "));
        format!("{w} {lag} {} {} {}\n", self.rms, self.sigma, self.top)
    }

    pub fn parse(text: &str) -> Option<Self> {
        let v: Vec<f64> = text.split_whitespace().flat_map(str::parse).collect();
        let [a, b, c, x, y, z, lag, rms, sigma, top] = v[..] else {
            return None;
        };
        let ok = v.iter().all(|v| v.abs() < 100.0) && (0.0..1.0).contains(&lag);
        ok.then_some(Self {
            w: [a, b, c],
            t: [x, y, z],
            lag: Duration::from_secs_f64(lag),
            rms: rms as f32,
            sigma: sigma as f32,
            top: top as f32,
        })
    }

    /// Move a share `a` of the way to `to`.
    fn blend(&self, to: &Self, a: f64) -> Self {
        let r = rot(self.w);
        let d = log(mul(rot(to.w), transpose(r))).map(|v| v * a);
        // Move the camera itself in a straight line, rather than t, which swings with r.
        let centre = |p: &Self| apply(transpose(rot(p.w)), [0.0; 3], p.t.map(|v| -v));
        let (c0, c1) = (centre(self), centre(to));
        let c: D3 = std::array::from_fn(|i| c0[i] + a * (c1[i] - c0[i]));
        let r = mul(rot(d), r);
        Self {
            w: log(r),
            t: apply(r, [0.0; 3], c).map(|v| -v),
            top: self.top + a as f32 * (to.top - self.top),
            ..*to
        }
    }
}

/// Finds how high the HMD is when the user stands upright: the greatest height at which it
/// spent some time. Taking the headset off or jumping is over too soon to count.
#[derive(Default)]
struct Standing {
    /// Seconds spent per STANDING_BIN of height.
    time: std::collections::BTreeMap<i32, f32>,
}

const STANDING_BIN: f32 = 0.02;
const STANDING_TIME: f32 = 3.0;

impl Standing {
    fn add(&mut self, y: f32, dt: f32) {
        if y.abs() < 10.0 {
            *self
                .time
                .entry((y / STANDING_BIN).floor() as i32)
                .or_default() += dt;
        }
    }

    fn height(&self) -> Option<f32> {
        // Two neighbouring bins, so that a height on their border counts too.
        let (i, a, b) = self.time.iter().rev().find_map(|(&i, &a)| {
            let b = self.time.get(&(i - 1)).copied().unwrap_or(0.0);
            (a + b >= STANDING_TIME).then_some((i, a, b))
        })?;
        Some((i as f32 + (0.5 * a - 0.5 * b) / (a + b)) * STANDING_BIN)
    }
}

fn push(q: &mut VecDeque<(Instant, V3)>, now: Instant, v: V3) {
    q.push_back((now, v));
    while q
        .front()
        .is_some_and(|(t, _)| now.saturating_duration_since(*t) > HISTORY)
    {
        q.pop_front();
    }
}

/// The last value before `at`, unless it is old.
fn recent(q: &VecDeque<(Instant, V3)>, at: Instant) -> Option<V3> {
    let (t, v) = q.iter().rfind(|(t, _)| *t <= at)?;
    (at - *t < Duration::from_millis(100)).then_some(*v)
}

#[derive(Clone)]
struct Sample {
    /// Where the camera saw the eyes, as x/z and y/z.
    ray: [f64; 2],
    hmd: [D3; LAGS],
}

/// Solves `a x = b` for symmetric positive definite `a`, with the inverse of `a`.
fn solve<const N: usize>(a: [[f64; N]; N], b: [f64; N]) -> Option<([f64; N], [[f64; N]; N])> {
    let mut m = a;
    let mut inv: [[f64; N]; N] =
        std::array::from_fn(|i| std::array::from_fn(|j| f64::from(i == j)));
    for i in 0..N {
        let p = (i..N).max_by(|x, y| m[*x][i].abs().total_cmp(&m[*y][i].abs()))?;
        if m[p][i].abs() < 1e-12 {
            return None;
        }
        m.swap(i, p);
        inv.swap(i, p);
        let d = m[i][i];
        for j in 0..N {
            m[i][j] /= d;
            inv[i][j] /= d;
        }
        for r in 0..N {
            if r != i {
                let f = m[r][i];
                for j in 0..N {
                    m[r][j] -= f * m[i][j];
                    inv[r][j] -= f * inv[i][j];
                }
            }
        }
    }
    let x = std::array::from_fn(|i| (0..N).map(|j| inv[i][j] * b[j]).sum());
    Some((x, inv))
}

/// Best translation for a fixed rotation (linear).
fn translation(s: &[Sample], lag: usize, r: M3) -> Option<D3> {
    let (mut a, mut b) = ([[0.0; 3]; 3], [0.0; 3]);
    for s in s {
        let q = apply(r, [0.0; 3], s.hmd[lag]);
        for (c, u) in s.ray.iter().enumerate() {
            // (q + t)[c] - u (q + t)[2] = 0
            let mut row = [0.0; 3];
            row[c] = 1.0;
            row[2] = -u;
            let rhs = u * q[2] - q[c];
            for i in 0..3 {
                b[i] += row[i] * rhs;
                for j in 0..3 {
                    a[i][j] += row[i] * row[j];
                }
            }
        }
    }
    solve(a, b).map(|v| v.0)
}

struct Fit {
    r: M3,
    t: D3,
    rms: f64,
    cov: [[f64; 6]; 6],
}

/// Robust cost, and normal equations for a rotation (applied on the left) and translation step.
fn linearise(s: &[Sample], lag: usize, r: M3, t: D3) -> (f64, f64, [[f64; 6]; 6], [f64; 6]) {
    let (mut cost, mut sum, mut h, mut g) = (0.0, 0.0, [[0.0; 6]; 6], [0.0; 6]);
    for s in s {
        let q = apply(r, [0.0; 3], s.hmd[lag]);
        let p: D3 = std::array::from_fn(|i| q[i] + t[i]);
        if p[2] < 0.1 {
            cost += 100.0;
            continue;
        }
        let e = [p[0] / p[2] - s.ray[0], p[1] / p[2] - s.ray[1]];
        let n = e[0].hypot(e[1]);
        let k = 3.0 * NOISE;
        let w = if n < k { 1.0 } else { k / n };
        cost += if n < k { n * n } else { k * (2.0 * n - k) };
        sum += w * n * n;
        for c in 0..2 {
            let mut d = [0.0; 3];
            d[c] = 1.0 / p[2];
            d[2] = -p[c] / (p[2] * p[2]);
            // d(p)/d(rotation step) = -[q]x
            let j = [
                d[2] * q[1] - d[1] * q[2],
                d[0] * q[2] - d[2] * q[0],
                d[1] * q[0] - d[0] * q[1],
                d[0],
                d[1],
                d[2],
            ];
            for a in 0..6 {
                g[a] -= w * j[a] * e[c];
                for b in 0..6 {
                    h[a][b] += w * j[a] * j[b];
                }
            }
        }
    }
    (cost, sum, h, g)
}

/// Levenberg-Marquardt from a given start.
fn refine(s: &[Sample], lag: usize, mut r: M3, mut t: D3, steps: usize) -> Option<Fit> {
    let mut damp = 1e-4;
    let (mut cost, mut sum, mut h, mut g) = linearise(s, lag, r, t);
    for _ in 0..steps {
        let mut a = h;
        for (i, row) in a.iter_mut().enumerate() {
            row[i] *= 1.0 + damp;
        }
        let Some((x, _)) = solve(a, g) else { break };
        let r2 = mul(rot([x[0], x[1], x[2]]), r);
        let t2 = std::array::from_fn(|i| t[i] + x[3 + i]);
        let new = linearise(s, lag, r2, t2);
        if new.0 < cost {
            let done = cost - new.0 < 1e-7 * cost;
            (r, t) = (r2, t2);
            (cost, sum, h, g) = new;
            damp = (damp * 0.2).max(1e-9);
            if done {
                break;
            }
        } else {
            damp *= 10.0;
            if damp > 1e6 {
                break;
            }
        }
    }
    let rms = (sum / s.len() as f64).sqrt();
    let noise = rms.max(NOISE).powi(2) / 2.0;
    let cov = solve(h, g)?.1.map(|row| row.map(|v| v * noise));
    Some(Fit { r, t, rms, cov })
}

/// Uncertainty in metres of a world point `x` as placed by the fit.
fn sigma_at(f: &Fit, x: D3) -> f64 {
    let q = apply(f.r, [0.0; 3], x);
    // p = q + t; dp = -[q]x dw + dt
    let j = [
        [0.0, q[2], -q[1], 1.0, 0.0, 0.0],
        [-q[2], 0.0, q[0], 0.0, 1.0, 0.0],
        [q[1], -q[0], 0.0, 0.0, 0.0, 1.0],
    ];
    j.iter()
        .map(|j| {
            (0..6)
                .map(|a| (0..6).map(|b| j[a] * f.cov[a][b] * j[b]).sum::<f64>())
                .sum::<f64>()
        })
        .sum::<f64>()
        .max(0.0)
        .sqrt()
}

/// `near` is an earlier solution to start from; without one all directions are tried.
fn fit(all: &[Sample], near: Option<&CamPose>) -> Option<CamPose> {
    let mid = 2;
    let thin =
        |n: usize| -> Vec<Sample> { all.iter().step_by(all.len().div_ceil(n)).cloned().collect() };
    let (few, s) = (thin(30), &thin(SOLVE)[..]);
    // Any heading, a few tilts; the camera is assumed to stand roughly upright.
    let mut starts = vec![];
    if let Some(c) = near {
        starts.push((0.0, rot(c.w), c.t));
    }
    for i in 0..if near.is_some() { 0 } else { 24 } {
        for tilt in [-15.0f64, 15.0, 45.0] {
            let (sy, cy) = (i as f64 / 24.0 * 2.0 * PI).sin_cos();
            let (sp, cp) = tilt.to_radians().sin_cos();
            // Level camera (x right, y down, z forward) turned by the heading, then tilted down.
            let level = [[cy, 0.0, sy], [0.0, -1.0, 0.0], [sy, 0.0, -cy]];
            let r = mul([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], level);
            if let Some(t) = translation(&few, mid, r) {
                starts.push((linearise(&few, mid, r, t).0, r, t));
            }
        }
    }
    starts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let best = starts
        .iter()
        .take(6)
        .filter_map(|(_, r, t)| refine(&few, mid, *r, *t, 30))
        .min_by(|a, b| a.rms.total_cmp(&b.rms))?;
    let fits: Vec<_> = (0..LAGS)
        .map(|l| refine(s, l, best.r, best.t, 15))
        .collect::<Option<_>>()?;
    let l = (0..LAGS).min_by(|a, b| fits[*a].rms.total_cmp(&fits[*b].rms))?;
    let f = &fits[l];
    // The error is quadratic around the best lag; find its minimum between the candidates.
    let sub = if l > 0 && l + 1 < LAGS {
        let e = [fits[l - 1].rms, f.rms, fits[l + 1].rms].map(|v| v * v);
        let d = e[0] - 2.0 * e[1] + e[2];
        if d > 1e-12 {
            (0.5 * (e[0] - e[2]) / d).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let n = s.len() as f64;
    let head: D3 = std::array::from_fn(|i| s.iter().map(|s| s.hmd[l][i]).sum::<f64>() / n);
    let feet = [head[0], head[1] - 1.6, head[2]];
    // Crouching is fine as long as it is not most of the time.
    let mut y: Vec<f64> = s.iter().map(|s| s.hmd[l][1]).collect();
    y.sort_by(f64::total_cmp);
    Some(CamPose {
        w: log(f.r),
        t: f.t,
        lag: LAG_STEP.mul_f64(l as f64 + sub),
        rms: f.rms as f32,
        sigma: sigma_at(f, feet) as f32,
        top: y[y.len() * 4 / 5] as f32,
    })
}

pub struct Calib {
    history: VecDeque<(Instant, V3)>,
    /// Where the HMD faced.
    faced: VecDeque<(Instant, V3)>,
    /// Left and right controller.
    hands: [VecDeque<(Instant, V3)>; 2],
    samples: Vec<Sample>,
    /// Samples taken since the last attempt to solve.
    fresh: usize,
    pub current: Option<CamPose>,
    /// What the trackers use: follows `current` smoothly.
    shown: Option<CamPose>,
    /// Looking for a new solution while the old one stays in use.
    recollecting: bool,
    /// `current` is from an earlier session and not confirmed yet; for how long it has fitted, s.
    unproven: Option<f32>,
    sigma: f32,
    off_since: Option<Instant>,
    /// Average distance between the eyes in the picture and where they should be.
    shift: [f32; 2],
    seen: Option<Instant>,
    standing: Standing,
    /// Solutions found, dropped or restored that nobody has looked at yet.
    pub news: Vec<(&'static str, CamPose)>,
}

impl Calib {
    pub fn new() -> Self {
        Self {
            history: VecDeque::new(),
            faced: VecDeque::new(),
            hands: Default::default(),
            samples: vec![],
            fresh: 0,
            current: None,
            shown: None,
            recollecting: false,
            unproven: None,
            sigma: f32::INFINITY,
            off_since: None,
            shift: [0.0; 2],
            seen: None,
            standing: Standing::default(),
            news: vec![],
        }
    }

    /// Forget everything but the last solution, e.g. for a new SteamVR session.
    pub fn reset(&mut self) {
        let last = self.current;
        *self = Self::new();
        self.restore(last);
    }

    /// Start with a solution of an earlier session. It is dropped soon if it does not fit.
    pub fn restore(&mut self, c: Option<CamPose>) {
        (self.current, self.shown) = (c, None);
        self.unproven = c.map(|_| 0.0);
        self.news.extend(c.map(|c| ("camera_restored", c)));
    }

    /// The solution, if it is worth keeping for the next session.
    pub fn proven(&self) -> Option<CamPose> {
        self.current
            .filter(|_| self.unproven.is_none() && !self.recollecting)
    }

    /// Calibrate again, keeping the current solution until a new one is found.
    pub fn recollect(&mut self) {
        self.samples.clear();
        self.fresh = 0;
        self.off_since = None;
        self.sigma = f32::INFINITY;
        self.shift = [0.0; 2];
        // The floor may have moved too. Until a new solution is found, the old one keeps its own.
        self.standing = Standing::default();
        self.recollecting = true;
    }

    /// Squared error of a solution on the collected samples; outliers count less.
    fn error(&self, c: &CamPose) -> f64 {
        let lag = (c.lag.as_secs_f64() / LAG_STEP.as_secs_f64()).round() as usize;
        linearise(&self.samples, lag.min(LAGS - 1), rot(c.w), c.t).0
    }

    pub fn collecting(&self) -> bool {
        self.current.is_none() || self.recollecting
    }

    /// 0 to 1.
    pub fn progress(&self) -> f32 {
        let n = self.samples.len() as f32 / MIN_SAMPLES as f32;
        let s = (GOOD as f32 / self.sigma).sqrt();
        (0.5 * n.min(1.0) + 0.5 * s.min(1.0)).min(0.99)
    }

    pub fn push_hmd(&mut self, now: Instant, p: V3) {
        if let Some((t, _)) = self.history.back() {
            let dt = now.saturating_duration_since(*t).as_secs_f32();
            self.standing.add(p[1], dt.min(0.05));
        }
        self.history.push_back((now, p));
        while self
            .history
            .front()
            .is_some_and(|(t, _)| now.saturating_duration_since(*t) > HISTORY)
        {
            self.history.pop_front();
        }
    }

    /// `f` as from `steamvr::front`.
    pub fn push_facing(&mut self, now: Instant, f: V3) {
        push(&mut self.faced, now, f);
    }

    /// `side` is 0 for the left controller, 1 for the right one.
    pub fn push_hand(&mut self, now: Instant, side: usize, p: V3) {
        push(&mut self.hands[side], now, p);
    }

    /// The controllers in camera space for a frame that arrived at `at`.
    pub fn hands(&self, at: Instant) -> [Option<V3>; 2] {
        [0, 1].map(|i| {
            let c = self.shown?;
            Some(c.to_cam(recent(&self.hands[i], at.checked_sub(c.lag)?)?))
        })
    }

    /// Where the HMD faces in a frame that arrived at `at`, in camera space.
    pub fn facing(&self, at: Instant) -> Option<V3> {
        let c = self.shown?;
        let f = recent(&self.faced, at.checked_sub(c.lag)?)?;
        let (a, b) = (c.to_cam(f), c.to_cam([0.0; 3]));
        Some(std::array::from_fn(|i| a[i] - b[i]))
    }

    /// HMD and controllers in SteamVR space, for someone whose floor is at `floor`.
    pub fn devices(&self, at: Instant, floor: f32) -> Option<crate::stand::Seen> {
        Some(crate::stand::Seen {
            hmd: recent(&self.history, at)?,
            face: recent(&self.faced, at)?,
            hands: [0, 1].map(|i| recent(&self.hands[i], at)),
            floor,
        })
    }

    /// Where the HMD was, or probably was if the next packet is not here yet.
    fn hmd_at(&self, at: Instant) -> Option<V3> {
        let i = self.history.iter().rposition(|(t, _)| *t <= at)?;
        let (t0, a) = self.history[i];
        let Some(&(t1, b)) = self.history.get(i + 1) else {
            if at - t0 >= Duration::from_millis(40) {
                return None;
            }
            let before = i.checked_sub(1).map(|i| self.history[i]);
            let Some((t, b)) = before.filter(|(t, _)| t0 - *t <= HOLE) else {
                return Some(a);
            };
            let d = sub(a, b);
            let k = (at - t0).min(AHEAD).as_secs_f32() / (t0 - t).as_secs_f32().max(PACKETS);
            let k = k.min(AHEAD_MAX / norm(d).max(1e-6));
            return Some(std::array::from_fn(|i| a[i] + k * d[i]));
        };
        if t1 - t0 > HOLE {
            return None;
        }
        let k = (at - t0).as_secs_f32() / (t1 - t0).as_secs_f32().max(1e-4);
        Some(std::array::from_fn(|i| a[i] + k * (b[i] - a[i])))
    }

    /// Solution to use for a frame `dt` seconds after the previous one.
    pub fn step(&mut self, dt: f32) -> Option<CamPose> {
        let current = self.current.as_mut()?;
        // Far lower means that the user has been crouching or sitting so far.
        let upright = self.standing.height().filter(|y| *y > current.top - 0.1);
        if let (Some(y), false) = (upright, self.recollecting) {
            current.top = y;
        }
        let to = *current;
        let a = 1.0 - (-dt / BLEND).exp();
        self.shown = Some(match &self.shown {
            Some(from) => from.blend(&to, a as f64),
            None => to,
        });
        self.shown
    }

    /// The HMD in camera space for a frame that arrived at `at`.
    pub fn head(&self, at: Instant) -> Option<V3> {
        let c = self.shown?;
        Some(c.to_cam(self.hmd_at(at.checked_sub(c.lag)?)?))
    }

    /// `ray` is where a frame that arrived at `at` shows the middle of the eyes (x/z, y/z).
    pub fn push_head(&mut self, at: Instant, ray: [f32; 2]) {
        if let (Some(p), false) = (self.head(at), self.collecting()) {
            let e = [p[0] / p[2] - ray[0], p[1] / p[2] - ray[1]];
            let dt = self
                .seen
                .map_or(0.0, |t| at.saturating_duration_since(t).as_secs_f32());
            for (s, e) in self.shift.iter_mut().zip(e) {
                *s += (dt.min(0.1) / SHIFT_TIME) * (e.clamp(-DRIFT, DRIFT) - *s);
            }
            if let Some(t) = &mut self.unproven {
                *t += dt.min(0.1);
                if *t > PROVEN {
                    self.unproven = None;
                }
            }
            if e[0].hypot(e[1]) < DRIFT {
                self.off_since = None;
            } else if self.unproven.is_some() {
                self.unproven = Some(0.0);
                if at.saturating_duration_since(*self.off_since.get_or_insert(at)) > UNFIT {
                    eprintln!("camera or play space moved since the last session");
                    let old = self.current;
                    *self = Self::new();
                    self.news.extend(old.map(|c| ("camera_dropped", c)));
                    return;
                }
            } else if at.saturating_duration_since(*self.off_since.get_or_insert(at)) > DRIFT_TIME {
                eprintln!("camera or play space moved, calibrating again");
                self.recollect();
            } else if self.shift[0].hypot(self.shift[1]) > SHIFT {
                eprintln!("camera shifted a little, calibrating again");
                self.recollect();
            }
        }
        self.seen = Some(at);
        let mut hmd = [[0.0; 3]; LAGS];
        for (i, h) in hmd.iter_mut().enumerate() {
            let Some(p) = at
                .checked_sub(LAG_STEP * i as u32)
                .and_then(|t| self.hmd_at(t))
            else {
                return;
            };
            *h = flip(p);
        }
        if let Some(s) = self.samples.last() {
            let d: D3 = std::array::from_fn(|i| s.hmd[0][i] - hmd[0][i]);
            if dot(d, d).sqrt() < SAMPLE_STEP as f64 {
                return;
            }
        }
        if self.samples.len() >= MAX_SAMPLES {
            self.samples.drain(..MAX_SAMPLES / 4);
        }
        self.samples.push(Sample {
            ray: ray.map(|v| v as f64),
            hmd,
        });
        self.fresh += 1;
        let settled = self.current.filter(|_| !self.recollecting);
        let wait = if settled.is_some() { IMPROVE } else { RETRY };
        if self.samples.len() < MIN_SAMPLES || self.fresh < wait {
            return;
        }
        self.fresh = 0;
        let Some(new) = fit(&self.samples, settled.as_ref()) else {
            return;
        };
        if new.rms > MAX_RMS as f32 {
            // Tracking errors, or the play space moved midway: old samples do not fit new ones.
            if self.collecting() && self.samples.len() > 3 * MIN_SAMPLES {
                eprintln!("calibration rejected: error {:.4}, starting over", new.rms);
                self.recollect();
            }
            return;
        }
        self.sigma = new.sigma;
        // The first solution comes from a small part of the room and can be off elsewhere. Later
        // ones replace it only if that clearly helps, so that the result settles.
        let better = self.current.is_none_or(|c| {
            new.sigma < 0.7 * c.sigma
                || self.error(&new) < CLEARLY_BETTER * CLEARLY_BETTER * self.error(&c)
        });
        if new.sigma < GOOD as f32 && (self.collecting() || better) {
            eprintln!(
                "camera found: tilt {:.1} deg, error {:.4}, +-{:.0} mm at the feet, lag {} ms, {} samples",
                new.pitch(),
                new.rms,
                new.sigma * 1e3,
                new.lag.as_millis(),
                self.samples.len()
            );
            self.current = Some(new);
            self.news.push(("camera_found", new));
            self.unproven = None;
            self.recollecting = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Camera at `c`, turned by `yaw` and tilted down by `pitch` and rolled, degrees.
    fn camera(c: V3, yaw: f64, pitch: f64, roll: f64) -> CamPose {
        let (sy, cy) = yaw.to_radians().sin_cos();
        let (sp, cp) = pitch.to_radians().sin_cos();
        let (sr, cr) = roll.to_radians().sin_cos();
        let level = [[cy, 0.0, sy], [0.0, -1.0, 0.0], [sy, 0.0, -cy]];
        let r = mul([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], level);
        let r = mul([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], r);
        CamPose {
            w: log(r),
            t: apply(r, [0.0; 3], flip(c)).map(|v| -v),
            lag: Duration::ZERO,
            rms: 0.0,
            sigma: 0.0,
            top: 0.0,
        }
    }

    fn walk(t: f32) -> V3 {
        let y = 1.6 + 0.03 * (t * 5.0).sin();
        [0.4 * (t * 1.1).cos(), y, 0.4 * (t * 0.7).sin()]
    }

    /// Runs `secs` of walking at 40 fps; `shift` moves the play space after 30 s.
    fn run(al: &mut Calib, cam: &CamPose, secs: u64, shift: f32) {
        let t0 = Instant::now() + Duration::from_secs(1);
        let mut seed = 1u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for ms in (0..secs * 1000).step_by(5) {
            let now = t0 + Duration::from_millis(ms);
            let s = if ms > 30_000 { shift } else { 0.0 };
            if ms % 10 == 0 {
                let p = walk(ms as f32 * 1e-3);
                al.push_hmd(now, [p[0] + s, p[1], p[2]]);
            }
            if ms % 25 == 0 && ms > 500 {
                let p = cam.to_cam(walk(ms as f32 * 1e-3 - 0.07));
                al.step(0.025);
                al.push_head(
                    now,
                    [p[0] / p[2] + 0.008 * noise(), p[1] / p[2] + 0.008 * noise()],
                );
            }
        }
    }

    fn near(a: V3, b: V3, d: f32) -> bool {
        crate::solve::norm(crate::solve::sub(a, b)) < d
    }

    #[test]
    fn world_and_camera_round_trip() {
        // Camera 1.3 m up at the origin, level, looking along +z (Unity forward).
        let c = camera([0.0, 1.3, 0.0], 0.0, 0.0, 0.0);
        assert!(near(c.to_cam([0.5, 1.3, 2.0]), [0.5, 0.0, 2.0], 1e-5));
        assert!(near(c.to_cam([0.0, 1.8, 2.0]), [0.0, -0.5, 2.0], 1e-5));
        let c = camera([0.3, 1.5, -1.0], 170.0, 16.0, 3.0);
        assert!((camera([0.0; 3], 40.0, 16.0, 0.0).pitch() - 16.0).abs() < 1e-3);
        let p = [0.2, 0.7, -2.0];
        assert!(near(c.to_world()(c.to_cam(p)), p, 1e-5));
    }

    #[test]
    fn finds_the_camera_and_the_lag() {
        for (yaw, pitch, roll) in [(178.0, 16.0, 2.0), (60.0, 0.0, -4.0), (-100.0, 35.0, 0.0)] {
            // Stand 2 m from the play space's middle, looking at it.
            let (s, c) = (yaw as f32).to_radians().sin_cos();
            let cam = camera([-2.0 * s, 1.4, -2.0 * c], yaw, pitch, roll);
            let mut al = Calib::new();
            run(&mut al, &cam, 30, 0.0);
            let got = al.current.expect("solution");
            assert!((got.lag.as_millis() as i64 - 70).abs() < 6, "{got:?}");
            // 1.6 m eyes belong to a 1.72 m person; the camera hangs at 1.4 m.
            assert!((got.height(1.72) - 1.4).abs() < 0.04, "{got:?}");
            for p in [[0.0, 0.0, 0.0], [0.3, 1.6, -0.3], [-0.3, 0.8, 0.3]] {
                let q = got.to_world()(cam.to_cam(p));
                assert!(near(p, q, 0.03), "{yaw}: {p:?} {q:?} {got:?}");
            }
        }
    }

    #[test]
    fn the_hmd_goes_on_for_a_moment_after_the_last_packet() {
        let t0 = Instant::now();
        let ms = |v: f32| t0 + Duration::from_secs_f32(v / 1e3);
        // Positions at these times, ms and m; then where the HMD is taken to be.
        let at = |packets: &[(f32, f32)], t: f32| {
            let mut c = Calib::new();
            packets
                .iter()
                .for_each(|(t, x)| c.push_hmd(ms(*t), [*x, 1.6, 0.0]));
            c.hmd_at(ms(t)).map(|p| p[0])
        };
        let near = |a: Option<f32>, b: f32| (a.unwrap() - b).abs() < 1e-5;
        let steady = [(0.0, 0.0), (10.0, 0.01), (20.0, 0.02)];
        for t in [5.0, 19.99, 20.0, 20.01, 28.0, 39.99] {
            assert!(near(at(&steady, t), t / 1e3), "{t}");
        }
        // Not for long, and without a jump at the end.
        assert!(near(at(&steady, 40.01), 0.04) && near(at(&steady, 59.0), 0.04));
        assert!(at(&steady, 60.1).is_none());
        // Too little to tell the speed.
        assert!(near(at(&steady[..1], 9.0), 0.0) && at(&[], 9.0).is_none());
        assert!(near(at(&[(0.0, 0.0), (101.0, 0.1)], 110.0), 0.1));
        // Two at once, and one that jumped.
        for packets in [[(10.0, 0.0), (10.0, 0.01)], [(0.0, 0.0), (10.0, 5.0)]] {
            let (last, x) = (packets[1].1, at(&packets, 25.0).unwrap());
            assert!((last..last + AHEAD_MAX + 1e-3).contains(&x), "{x}");
        }
    }

    #[test]
    fn follows_a_recentred_play_space() {
        let cam = camera([0.0, 1.4, 2.0], 180.0, 16.0, 0.0);
        let mut al = Calib::new();
        run(&mut al, &cam, 75, 1.0);
        let q = al.step(10.0).expect("solution").to_world()(cam.to_cam([0.0, 0.0, 0.0]));
        assert!(near(q, [1.0, 0.0, 0.0], 0.04), "{q:?}");
    }

    #[test]
    fn earlier_solution_is_used_if_it_fits() {
        let c = camera([0.5, 1.9, -1.2], 10.0, 35.0, 1.0);
        let mut al = Calib::new();
        run(&mut al, &c, 40, 0.0);
        let text = al.proven().unwrap().to_text();
        for (moved, fits) in [(0.0, true), (0.8, false)] {
            let mut next = Calib::new();
            next.restore(CamPose::parse(&text));
            assert!(next.current.is_some());
            let c = camera([0.5 + moved, 1.9, -1.2], 10.0, 35.0, 1.0);
            run(&mut next, &c, 6, 0.0);
            assert_eq!(next.current.is_some(), fits);
        }
        assert!(CamPose::parse("1 2 3").is_none());
    }

    #[test]
    fn standing_still_is_not_enough() {
        let cam = camera([0.0, 1.4, 2.0], 180.0, 16.0, 0.0);
        let mut al = Calib::new();
        let t0 = Instant::now() + Duration::from_secs(1);
        for i in 0..4000u32 {
            let now = t0 + Duration::from_millis(10) * i;
            // Nodding in place: enough movement for samples, not for a solution.
            let p = [0.0, 1.6 + 0.05 * (i as f32 * 0.03).sin(), 0.0];
            al.push_hmd(now, p);
            let c = cam.to_cam(p);
            al.push_head(now, [c[0] / c[2], c[1] / c[2]]);
        }
        assert!(al.current.is_none(), "{:?}", al.current);
    }

    #[test]
    fn blending_takes_the_short_way() {
        let a = camera([0.0, 1.4, 2.0], 179.0, 16.0, 0.0);
        let b = camera([0.1, 1.4, 2.0], -179.0, 16.0, 0.0);
        let m = a.blend(&b, 0.5).to_world()([0.0, 0.0, 2.0]);
        let want = camera([0.05, 1.4, 2.0], 180.0, 16.0, 0.0).to_world()([0.0, 0.0, 2.0]);
        assert!(near(m, want, 1e-3), "{m:?} {want:?}");
    }
}
