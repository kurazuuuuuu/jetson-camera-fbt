//! Lifts image keypoints + relative depth to metric 3D using known body size.
use crate::image::Turn;
use crate::pose::Keypoint;

pub type V3 = [f32; 3];
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mid(a: V3, b: V3) -> V3 {
    [
        (a[0] + b[0]) / 2.0,
        (a[1] + b[1]) / 2.0,
        (a[2] + b[2]) / 2.0,
    ]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn norm(a: V3) -> f32 {
    a.iter().map(|v| v * v).sum::<f32>().sqrt()
}
pub fn unit(a: V3) -> Option<V3> {
    let n = norm(a);
    (n > 1e-4).then(|| a.map(|v| v / n))
}

/// Joint pairs and length as a fraction of stature (Drillis & Contini).
const SEGMENTS: [(usize, usize, f32); 8] = [
    (5, 7, 0.186),
    (6, 8, 0.186),
    (7, 9, 0.146),
    (8, 10, 0.146),
    (11, 13, 0.245),
    (12, 14, 0.245),
    (13, 15, 0.246),
    (14, 16, 0.246),
];
const Z_MIN: f32 = 0.5;
const Z_MAX: f32 = 10.0;

/// Calibrated lens: equidistant fisheye model as in OpenCV's cv2.fisheye.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    w: f32,
    h: f32,
    f: [f32; 2],
    c: [f32; 2],
    k: [f32; 4],
}

impl Lens {
    /// Parses "w h fx fy cx cy k1 k2 k3 k4" as written by tools/calibrate.py.
    pub fn parse(text: &str) -> Option<Self> {
        let v: Vec<f32> = text
            .split_whitespace()
            .map(|x| x.parse().ok())
            .collect::<Option<_>>()?;
        let v: [f32; 10] = v.try_into().ok()?;
        let ok = v.iter().all(|x| x.is_finite()) && v[..4].iter().all(|x| *x > 0.0);
        ok.then_some(Self {
            w: v[0],
            h: v[1],
            f: [v[2], v[3]],
            c: [v[4], v[5]],
            k: [v[6], v[7], v[8], v[9]],
        })
    }

    /// What `parse` reads.
    pub fn to_text(self) -> String {
        let ([fx, fy], [cx, cy]) = (self.f, self.c);
        let k = self.k.map(|k| k.to_string()).join(" ");
        format!("{} {} {fx} {fy} {cx} {cy} {k}", self.w, self.h)
    }

    /// The same lens for pictures that were made upright. Its distortion is alike in all directions.
    pub fn turned(self, turn: Turn) -> Self {
        let ([fx, fy], [cx, cy]) = (self.f, self.c);
        let c = match turn {
            Turn::None => return self,
            Turn::Right => [self.h - 1.0 - cy, cx],
            Turn::Left => [cy, self.w - 1.0 - cx],
        };
        Self {
            w: self.h,
            h: self.w,
            f: [fy, fx],
            c,
            ..self
        }
    }

    /// Whether the calibration applies to this frame size (same aspect ratio).
    pub fn fits(&self, w: usize, h: usize) -> bool {
        (w as f32 * self.h / (h as f32 * self.w) - 1.0).abs() < 0.01
    }

    /// Pixel in a frame of width `w` to the ideal pinhole direction (x/z, y/z).
    fn undistort(&self, u: f32, v: f32, w: usize) -> [f32; 2] {
        let s = self.w / w as f32;
        let x = (u * s - self.c[0]) / self.f[0];
        let y = (v * s - self.c[1]) / self.f[1];
        let rd = x.hypot(y);
        if rd < 1e-6 {
            return [x, y];
        }
        // Bisection is safe even where the polynomial flattens out.
        let distort = |t: f32| {
            let t2 = t * t;
            t * (1.0 + t2 * (self.k[0] + t2 * (self.k[1] + t2 * (self.k[2] + t2 * self.k[3]))))
        };
        // Stop short of 90 degrees, where the pinhole direction diverges.
        let (mut lo, mut hi) = (0.0, 1.45);
        for _ in 0..24 {
            let m = (lo + hi) / 2.0;
            if distort(m) < rd {
                lo = m
            } else {
                hi = m
            }
        }
        let k = lo.tan() / rd;
        [x * k, y * k]
    }
}

#[derive(Clone, Copy)]
pub struct Camera {
    pub f: f32,
    pub cx: f32,
    pub cy: f32,
}

impl Camera {
    /// The angle is that of the longer side, also if the camera stands on its side.
    pub fn from_hfov(w: usize, h: usize, hfov_deg: f32) -> Self {
        let f = w.max(h) as f32 / 2.0 / (hfov_deg.to_radians() / 2.0).tan();
        Self {
            f,
            cx: w as f32 / 2.0,
            cy: h as f32 / 2.0,
        }
    }

    /// Ideal camera for a calibrated lens; keypoints must go through `rectify` first.
    pub fn from_lens(w: usize, h: usize, lens: &Lens) -> Self {
        let f = (lens.f[0] * w as f32 / lens.w).max(1.0);
        Self {
            f,
            cx: w as f32 / 2.0,
            cy: h as f32 / 2.0,
        }
    }

    /// Move keypoints to where this ideal camera would have seen them.
    pub fn rectify(&self, k: &mut [Keypoint], lens: &Lens, w: usize) {
        for k in k {
            let [x, y] = lens.undistort(k.u, k.v, w);
            (k.u, k.v) = (self.cx + self.f * x, self.cy + self.f * y);
        }
    }

    /// Direction (x/z, y/z) of a keypoint this ideal camera sees.
    pub fn ray(&self, k: &Keypoint) -> [f32; 2] {
        [(k.u - self.cx) / self.f, (k.v - self.cy) / self.f]
    }

    /// Camera space: x right, y down, z forward, metres.
    pub fn lift(&self, k: &Keypoint, root_z: f32) -> V3 {
        let z = (root_z + k.z).max(0.1);
        [
            (k.u - self.cx) / self.f * z,
            (k.v - self.cy) / self.f * z,
            z,
        ]
    }
}

/// Typical error of a bone's relative depth as reported by the network, metres.
const DEPTH_NOISE: f32 = 0.10;

/// Noise makes straight limbs look bent in depth, never the reverse, which biases both
/// posture and distance. Remove the part of a depth difference that noise explains.
fn denoise(dz: f32) -> f32 {
    dz.signum() * (dz * dz - DEPTH_NOISE * DEPTH_NOISE).max(0.0).sqrt()
}

/// Distance of the body root that best reproduces the expected limb lengths.
pub fn root_distance(k: &[Keypoint], cam: &Camera, height: f32, thr: f32) -> Option<f32> {
    let segs: Vec<_> = SEGMENTS
        .iter()
        .filter(|s| k[s.0].score > thr && k[s.1].score > thr)
        .collect();
    if segs.len() < 3 {
        return None;
    }
    let cost = |z: f32| -> f32 {
        segs.iter()
            .map(|s| {
                let (mut a, mut b) = (k[s.0], k[s.1]);
                let (mid, half) = ((a.z + b.z) / 2.0, denoise(a.z - b.z) / 2.0);
                (a.z, b.z) = (mid + half, mid - half);
                let l = norm(sub(cam.lift(&a, z), cam.lift(&b, z)));
                let e = (l / (s.2 * height) - 1.0).abs();
                // Huber: one badly foreshortened limb must not dominate.
                if e < 0.15 {
                    e * e
                } else {
                    0.3 * e - 0.0225
                }
            })
            .sum()
    };
    let step = 0.1;
    let n = ((Z_MAX - Z_MIN) / step) as usize;
    let best = (0..=n)
        .map(|i| Z_MIN + i as f32 * step)
        .min_by(|a, b| cost(*a).total_cmp(&cost(*b)))?;
    let (mut lo, mut hi) = (best - step, best + step);
    for _ in 0..20 {
        let (a, b) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
        if cost(a) < cost(b) {
            hi = b
        } else {
            lo = a
        }
    }
    Some((lo + hi) / 2.0)
}

/// Bones used to correct depth: joints and length as a fraction of stature.
const BONES: [(usize, usize, f32); 12] = [
    (5, 7, 0.186),
    (6, 8, 0.186),
    (7, 9, 0.146),
    (8, 10, 0.146),
    (11, 13, 0.245),
    (12, 14, 0.245),
    (13, 15, 0.246),
    (14, 16, 0.246),
    (5, 11, 0.288),
    (6, 12, 0.288),
    (5, 6, 0.21),
    (11, 12, 0.11),
];
const FIRST: usize = 5;
/// Root distance plus the depth of joints 5..=16.
const VARS: usize = 13;
/// Expected errors of the network's depth: per joint (weak), and along a bone after denoising.
const DEPTH_SIGMA: f32 = 0.30;
const SLOPE_SIGMA: f32 = 0.10;
/// Expected relative error of the bone lengths.
const BONE_SIGMA: f32 = 0.04;
/// How far the root distance may move per frame, metres.
const ROOT_SIGMA: f32 = 0.05;

/// Refine root distance and joint depths so that bones keep their length, using the
/// network's depth as a prior. A limb seen at full length must lie in the image plane;
/// a foreshortened one keeps the bend direction the network chose.
/// Returns the root distance and writes corrected depths into `k`.
pub fn fit_depth(
    k: &mut [Keypoint],
    cam: &Camera,
    height: f32,
    thr: f32,
    start: f32,
    prev: Option<f32>,
) -> f32 {
    let ray = |i: usize| [(k[i].u - cam.cx) / cam.f, (k[i].v - cam.cy) / cam.f, 1.0];
    let bones: Vec<_> = BONES
        .iter()
        .filter(|b| k[b.0].score > thr && k[b.1].score > thr)
        .map(|b| (b.0 - FIRST, b.1 - FIRST, ray(b.0), ray(b.1), b.2 * height))
        .collect();
    let prior: [f32; VARS - 1] = std::array::from_fn(|i| k[FIRST + i].z);
    let anchor = prev.unwrap_or(start);
    let mut x = [0.0f32; VARS];
    x[0] = start;
    x[1..].copy_from_slice(&prior);
    for _ in 0..10 {
        // Gauss-Newton normal equations.
        let mut a = [[0.0f32; VARS]; VARS];
        let mut g = [0.0f32; VARS];
        let w = ROOT_SIGMA.powi(-2) * if prev.is_some() { 1.0 } else { 0.01 };
        a[0][0] += w;
        g[0] += w * (x[0] - anchor);
        let w = DEPTH_SIGMA.powi(-2);
        for i in 0..VARS - 1 {
            a[i + 1][i + 1] += w;
            g[i + 1] += w * (x[i + 1] - prior[i]);
        }
        for &(i, j, ri, rj, len) in &bones {
            let w = SLOPE_SIGMA.powi(-2);
            let r = x[i + 1] - x[j + 1] - denoise(prior[i] - prior[j]);
            g[i + 1] += w * r;
            g[j + 1] -= w * r;
            a[i + 1][i + 1] += w;
            a[j + 1][j + 1] += w;
            a[i + 1][j + 1] -= w;
            a[j + 1][i + 1] -= w;

            let (zi, zj) = (x[0] + x[i + 1], x[0] + x[j + 1]);
            let d: V3 = std::array::from_fn(|c| ri[c] * zi - rj[c] * zj);
            let l = norm(d).max(1e-3);
            let r = l / len - 1.0;
            let dot = |r: V3| (d[0] * r[0] + d[1] * r[1] + d[2] * r[2]) / (l * len);
            let (di, dj) = (dot(ri), -dot(rj));
            // Huber weight: clothing and occlusion produce outliers.
            let w = BONE_SIGMA.powi(-2) * (3.0 * BONE_SIGMA / r.abs().max(1e-6)).min(1.0);
            let jac = [(0, di + dj), (i + 1, di), (j + 1, dj)];
            for (p, jp) in jac {
                g[p] += w * jp * r;
                for (q, jq) in jac {
                    a[p][q] += w * jp * jq;
                }
            }
        }
        let step = solve_spd(a, g);
        for (x, s) in x.iter_mut().zip(step) {
            *x -= s.clamp(-0.3, 0.3);
        }
        x[0] = x[0].clamp(Z_MIN, Z_MAX);
    }
    // Face and feet have no bones here; they move with the joint they hang from.
    let delta = |i: usize| x[i - FIRST + 1] - prior[i - FIRST];
    let (neck, left, right) = ((delta(5) + delta(6)) / 2.0, delta(15), delta(16));
    for (i, k) in k.iter_mut().enumerate().take(23) {
        k.z = match i {
            0..=4 => k.z + neck,
            5..=16 => x[i - FIRST + 1],
            17..=19 => k.z + left,
            _ => k.z + right,
        };
    }
    x[0]
}

/// Solve a symmetric positive definite system by Cholesky factorisation.
fn solve_spd(mut a: [[f32; VARS]; VARS], mut b: [f32; VARS]) -> [f32; VARS] {
    for i in 0..VARS {
        for j in 0..=i {
            let s = a[i][j] - (0..j).map(|k| a[i][k] * a[j][k]).sum::<f32>();
            a[i][j] = if i == j {
                s.max(1e-6).sqrt()
            } else {
                s / a[j][j]
            };
        }
        b[i] = (b[i] - (0..i).map(|k| a[i][k] * b[k]).sum::<f32>()) / a[i][i];
    }
    for i in (0..VARS).rev() {
        b[i] = (b[i] - (i + 1..VARS).map(|k| a[k][i] * b[k]).sum::<f32>()) / a[i][i];
    }
    b
}

/// Camera space to a Unity-style room: x right, y up, z forward (left-handed),
/// turned so that a person facing the camera faces +z. `pitch` > 0 = camera tilted down.
pub fn to_room(p: V3, cam_height: f32, pitch: f32) -> V3 {
    let (s, c) = pitch.sin_cos();
    let down = p[1] * c + p[2] * s;
    let fwd = p[2] * c - p[1] * s;
    [-p[0], cam_height - down, -fwd]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_distance_of_synthetic_body() {
        let cam = Camera::from_hfov(1280, 720, 70.0);
        let (h, z0) = (1.7, 2.8);
        let mut k = vec![
            Keypoint {
                score: 1.0,
                ..Default::default()
            };
            133
        ];
        let mut put = |i: usize, p: V3| {
            k[i].u = cam.cx + cam.f * p[0] / p[2];
            k[i].v = cam.cy + cam.f * p[1] / p[2];
            k[i].z = p[2] - z0;
        };
        for (side, s) in [(0, 1.0), (1, -1.0)] {
            let sh = [0.18 * s, -0.5, z0];
            let el = [sh[0], sh[1] + 0.186 * h * 0.8, z0 - 0.186 * h * 0.6];
            let hip = [0.1 * s, 0.0, z0];
            let kn = [hip[0], 0.245 * h, z0];
            put(5 + side, sh);
            put(7 + side, el);
            put(9 + side, [el[0], el[1], el[2] - 0.146 * h]);
            put(11 + side, hip);
            put(13 + side, kn);
            put(15 + side, [kn[0], kn[1] + 0.246 * h, z0]);
        }
        let z = root_distance(&k, &cam, h, 0.3).unwrap();
        // Denoising assumes imperfect depth, so exact input lands slightly off.
        assert!((z - z0).abs() < 0.06, "{z}");
    }

    #[test]
    fn room_axes() {
        assert_eq!(to_room([1.0, 0.5, 2.0], 1.0, 0.0), [-1.0, 0.5, -2.0]);
        // Camera 1 m up, tilted down 45 deg: the optical axis hits the floor 1 m ahead.
        let p = to_room([0.0, 0.0, 2f32.sqrt()], 1.0, 45f32.to_radians());
        assert!(p[1].abs() < 1e-5 && (p[2] + 1.0).abs() < 1e-5);
    }

    /// A standing body whose true joints lie in one plane, with noisy network depth.
    #[test]
    fn straightens_noisy_depth() {
        let cam = Camera::from_hfov(1280, 720, 70.0);
        let (h, z0) = (1.7, 3.0);
        let mut k = vec![
            Keypoint {
                score: 1.0,
                ..Default::default()
            };
            133
        ];
        for (i, s) in [(0usize, 1.0f32), (1, -1.0)] {
            let x = [
                0.105 * s,
                0.105 * s,
                0.105 * s,
                0.055 * s,
                0.055 * s,
                0.055 * s,
            ];
            let y = [-0.288, -0.102, 0.044, 0.0, 0.245, 0.491];
            for (n, j) in [5, 7, 9, 11, 13, 15].into_iter().enumerate() {
                k[j + i].u = cam.cx + cam.f * x[n] * h / z0;
                k[j + i].v = cam.cy + cam.f * y[n] * h / z0;
            }
            k[11 + i].z = -0.15; // hips pushed towards the camera
            k[13 + i].z = -0.05;
        }
        let bend = |k: &[Keypoint]| (k[11].z - (k[5].z + k[15].z) / 2.0).abs();
        let before = bend(&k);
        let start = root_distance(&k, &cam, h, 0.3).unwrap();
        let root = fit_depth(&mut k, &cam, h, 0.3, start, None);
        assert!(bend(&k) < before * 0.5, "{} -> {}", before, bend(&k));
        assert!((root + k[11].z - z0).abs() < 0.15, "{root}");
    }

    #[test]
    fn undistort_matches_opencv() {
        // Reference: cv2.fisheye.undistortPoints with the same parameters.
        let l = Lens::parse("1280 720 600 605 650 350 -0.03 0.004 0 0").unwrap();
        for (p, want) in [
            ([100.0f32, 60.0], [-1.600752f32, -0.837058]),
            ([1200.0f32, 650.0], [1.620842f32, 0.876789]),
            ([700.0f32, 340.0], [0.083553f32, -0.016572]),
        ] {
            let got = l.undistort(p[0], p[1], 1280);
            assert!(
                (got[0] - want[0]).abs() < 2e-3 && (got[1] - want[1]).abs() < 2e-3,
                "{got:?} {want:?}"
            );
            let half = l.undistort(p[0] / 2.0, p[1] / 2.0, 640);
            assert!((half[0] - got[0]).abs() < 1e-4);
        }
        // Pixel (100, 60) after turning the picture.
        for (turn, u, v) in [(Turn::Right, 659.0, 100.0), (Turn::Left, 60.0, 1179.0)] {
            let t = l.turned(turn);
            let ([x, y], got) = (l.undistort(100.0, 60.0, 1280), t.undistort(u, v, 720));
            let want = if turn == Turn::Right {
                [-y, x]
            } else {
                [y, -x]
            };
            assert!(
                t.fits(720, 1280) && (got[0] - want[0]).abs() + (got[1] - want[1]).abs() < 1e-3
            );
        }
        assert!(l.fits(640, 360) && !l.fits(640, 480));
        assert!(Lens::parse("1 2 3").is_none());
    }
}
