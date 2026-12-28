//! Fills in tracker poses between camera frames, so SteamVR sees motion at display rate.
//!
//! Each pose runs ahead along its velocity, and the error found when the next frame arrives is
//! faded out instead of jumping.
use std::time::{Duration, Instant};

/// Position x y z, quaternion x y z w.
pub type Pose = [f32; 7];

/// How far ahead of the last frame motion is trusted to continue.
const HORIZON: f32 = 0.04;
/// Time constant for fading out prediction errors.
const FADE: f32 = 0.06;
/// Weight of the newest frame in the velocity estimate. Prediction multiplies noise: 0.8 here
/// doubled the jitter of real recordings to save about 12 ms of lag.
const VEL_WEIGHT: f32 = 0.3;
/// Share of the velocity used; rotation is noisier relative to its speed.
const GAIN_POS: f32 = 1.0;
const GAIN_ROT: f32 = 0.4;
/// Longer gaps than this carry no usable velocity.
const GAP: f32 = 0.15;
/// Faster than a person moves (m/s): the tracker was re-acquired or realigned, so jump.
const JUMP: f32 = 12.0;
/// Without new frames for this long there is nothing to send; the driver then expires the pose.
const STALE: Duration = Duration::from_millis(150);

#[derive(Clone, Copy)]
struct Key {
    at: Instant,
    pose: Pose,
    vel: Pose,
    offset: Pose,
}

impl Key {
    fn at(&self, now: Instant) -> Pose {
        let a = now.saturating_duration_since(self.at).as_secs_f32();
        let (ahead, fade) = (a.min(HORIZON), (-a / FADE).exp());
        let mut p: Pose = std::array::from_fn(|i| {
            let gain = if i < 3 { GAIN_POS } else { GAIN_ROT };
            self.pose[i] + gain * self.vel[i] * ahead + self.offset[i] * fade
        });
        let n = p[3..].iter().map(|v| v * v).sum::<f32>().sqrt();
        if n > 1e-3 {
            p[3..].iter_mut().for_each(|v| *v /= n);
        } else {
            p[3..].copy_from_slice(&self.pose[3..]);
        }
        p
    }
}

#[derive(Default)]
pub struct Track(Option<Key>);

impl Track {
    pub fn push(&mut self, now: Instant, mut pose: Pose) {
        let mut key = Key {
            at: now,
            pose,
            vel: [0.0; 7],
            offset: [0.0; 7],
        };
        if let Some(k) = &self.0 {
            // q and -q are the same rotation; stay on the side we are on.
            if (3..7).map(|i| pose[i] * k.pose[i]).sum::<f32>() < 0.0 {
                pose[3..].iter_mut().for_each(|v| *v = -*v);
                key.pose = pose;
            }
            let dt = now.saturating_duration_since(k.at).as_secs_f32().max(1e-3);
            let speed = (0..3)
                .map(|i| (pose[i] - k.pose[i]).powi(2))
                .sum::<f32>()
                .sqrt()
                / dt;
            if dt < GAP && speed < JUMP {
                let shown = k.at(now);
                key.offset = std::array::from_fn(|i| shown[i] - pose[i]);
                key.vel = std::array::from_fn(|i| {
                    k.vel[i] + VEL_WEIGHT * ((pose[i] - k.pose[i]) / dt - k.vel[i])
                });
            }
        }
        self.0 = Some(key);
    }

    pub fn at(&self, now: Instant) -> Option<Pose> {
        self.0
            .as_ref()
            .filter(|k| now.saturating_duration_since(k.at) < STALE)
            .map(|k| k.at(now))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
    fn pose(x: f32, q: [f32; 4]) -> Pose {
        [x, 0.0, 0.0, q[0], q[1], q[2], q[3]]
    }
    fn ms(v: u64) -> Duration {
        Duration::from_millis(v)
    }

    #[test]
    fn steady_motion_is_continued_without_lag() {
        let (t, mut k) = (Instant::now(), Track::default());
        for i in 0..20 {
            k.push(t + ms(i * 25), pose(i as f32 * 0.025, Q));
        }
        for d in [0, 6, 12, 24] {
            let x = k.at(t + ms(475 + d)).unwrap()[0];
            assert!((x - (0.475 + d as f32 * 1e-3)).abs() < 1e-3, "{d}: {x}");
        }
    }

    #[test]
    fn a_wrong_prediction_fades_instead_of_jumping() {
        let (t, mut k) = (Instant::now(), Track::default());
        for i in 0..20 {
            k.push(t + ms(i * 25), pose(i as f32 * 0.025, Q));
        }
        let now = t + ms(500);
        let before = k.at(now).unwrap()[0];
        k.push(now, pose(0.475, Q));
        assert!((k.at(now).unwrap()[0] - before).abs() < 1e-5);
    }

    #[test]
    fn rejumps_sign_flips_and_expiry() {
        let (t, mut k) = (Instant::now(), Track::default());
        k.push(t, pose(0.0, Q));
        k.push(t + ms(25), pose(0.0, [0.0, 0.0, 0.0, -1.0]));
        assert!((k.at(t + ms(30)).unwrap()[6] - 1.0).abs() < 1e-5);
        k.push(t + ms(50), pose(3.0, Q));
        assert_eq!(k.at(t + ms(60)).unwrap()[0], 3.0);
        assert!(k.at(t + ms(300)).is_none());
    }
}
