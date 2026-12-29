//! Fills in tracker poses between camera frames, so SteamVR sees motion at display rate.
//!
//! Each pose runs ahead along its velocity from the time when its picture arrived, and the error
//! found when the next one comes in is faded out instead of jumping.
use std::time::{Duration, Instant};

/// Position x y z, quaternion x y z w.
pub type Pose = [f32; 7];

/// How long after the last pose came in motion is trusted to continue.
const HORIZON: f32 = 0.04;
/// The most, s, that the pose may have taken from its picture and still be made up for in full.
const LATENCY: f32 = 0.06;
/// Time constant for fading out prediction errors.
const FADE: f32 = 0.06;
/// Time constant of the velocity estimate. Prediction multiplies noise, but on real recordings 60 ms
/// made resting feet only a few percent steadier and moving ones 5 ms later.
const VEL_TIME: f32 = 0.034;
/// Share of the velocity used; rotation is noisier relative to its speed.
const GAIN_POS: f32 = 1.0;
const GAIN_ROT: f32 = 0.4;
/// Speed, m/s, at which half of the lead is used. Without this it would make resting feet shake.
const LEAD_SPEED: f32 = 0.1;
/// Pictures come at least this far apart, s, even if two arrive at once.
const STEP: f32 = 0.005;
/// Faster than a person moves (m/s): the tracker was re-acquired or realigned, so jump.
const JUMP: f32 = 12.0;
/// Without new poses for this long there is nothing to send, and the driver then expires the last one.
/// A later one starts afresh.
const STALE: Duration = Duration::from_millis(150);

#[derive(Clone, Copy)]
struct Key {
    /// When the picture arrived, and when its pose came in.
    at: Instant,
    since: Instant,
    pose: Pose,
    vel: Pose,
    offset: Pose,
    /// How far to run ahead of now, s.
    lead: f32,
}

impl Key {
    fn at(&self, now: Instant) -> Pose {
        let after = |t| now.saturating_duration_since(t).as_secs_f32();
        let latency = self.since.saturating_duration_since(self.at).as_secs_f32();
        let ahead = after(self.at).min(latency.min(LATENCY) + HORIZON);
        let fade = (-after(self.since) / FADE).exp();
        let square = self.vel[..3].iter().map(|v| v * v).sum::<f32>();
        let lead = self.lead * square / (square + LEAD_SPEED * LEAD_SPEED);
        let mut p: Pose = std::array::from_fn(|i| {
            // Turning is not led: the angles are too noisy for it.
            let (gain, ahead) = if i < 3 {
                (GAIN_POS, ahead + lead)
            } else {
                (GAIN_ROT, ahead)
            };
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
    /// `at` is when the picture arrived; `lead` is how far ahead of now to show the pose, s.
    pub fn push(&mut self, now: Instant, at: Instant, mut pose: Pose, lead: f32) {
        let mut key = Key {
            at,
            since: now,
            pose,
            vel: [0.0; 7],
            offset: [0.0; 7],
            lead,
        };
        if let Some(k) = &self.0 {
            // q and -q are the same rotation; stay on the side we are on.
            if (3..7).map(|i| pose[i] * k.pose[i]).sum::<f32>() < 0.0 {
                pose[3..].iter_mut().for_each(|v| *v = -*v);
                key.pose = pose;
            }
            let dt = at.saturating_duration_since(k.at).as_secs_f32().max(STEP);
            let speed = (0..3)
                .map(|i| (pose[i] - k.pose[i]).powi(2))
                .sum::<f32>()
                .sqrt()
                / dt;
            if now.saturating_duration_since(k.since) < STALE && speed < JUMP {
                let new = 1.0 - (-dt / VEL_TIME).exp();
                key.vel = std::array::from_fn(|i| {
                    k.vel[i] + new * ((pose[i] - k.pose[i]) / dt - k.vel[i])
                });
                let (shown, next) = (k.at(now), key.at(now));
                key.offset = std::array::from_fn(|i| shown[i] - next[i]);
            }
        }
        self.0 = Some(key);
    }

    pub fn at(&self, now: Instant) -> Option<Pose> {
        self.0
            .as_ref()
            .filter(|k| now.saturating_duration_since(k.since) < STALE)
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

    /// 1 m/s for `long` ms; the pose comes in `late` ms after the picture.
    fn moving(t: Instant, long: u64, step: u64, late: u64) -> Track {
        let mut k = Track::default();
        for at in (0..=long).step_by(step as usize) {
            k.push(
                t + ms(at + late),
                t + ms(at),
                pose(at as f32 * 1e-3, Q),
                0.0,
            );
        }
        k
    }

    #[test]
    fn steady_motion_is_continued_without_lag() {
        let t = Instant::now();
        // The last one is like the slowest network.
        for (step, late) in [(24, 0), (8, 8), (12, 24), (32, 40)] {
            let k = moving(t, 480, step, late);
            for d in [0, 6, 12, 23, 32] {
                let now = 480 + late + d;
                let x = k.at(t + ms(now)).unwrap()[0];
                assert!((x - now as f32 * 1e-3).abs() < 1e-3, "{now}: {x}");
            }
        }
    }

    #[test]
    fn a_wrong_prediction_fades_instead_of_jumping() {
        let t = Instant::now();
        let mut k = moving(t, 480, 24, 8);
        let now = t + ms(512);
        let before = k.at(now).unwrap()[0];
        k.push(now, t + ms(504), pose(0.48, Q), 0.0);
        assert!((k.at(now).unwrap()[0] - before).abs() < 1e-5);
    }

    #[test]
    fn motion_is_not_continued_for_long() {
        let t = Instant::now();
        for (late, most) in [(8, 48), (40, 80), (90, 100)] {
            let k = moving(t, 480, 8, late);
            let x = k.at(t + ms(480 + late + 140)).unwrap()[0];
            assert!((x - 0.48 - most as f32 * 1e-3).abs() < 5e-3, "{late}: {x}");
        }
    }

    #[test]
    fn what_is_still_shown_does_not_jump() {
        let t = Instant::now();
        let mut k = moving(t, 480, 24, 40);
        // The next picture comes late, and its pose sooner.
        let now = t + ms(660);
        let before = k.at(now).unwrap()[0];
        k.push(now, t + ms(632), pose(0.6, Q), 0.0);
        assert!((k.at(now).unwrap()[0] - before).abs() < 1e-5);
    }

    #[test]
    fn lead_moves_what_moves() {
        let t = Instant::now();
        // From 1 m/s and 1 cm/s, where it would only be noise.
        for (speed, want) in [(1.0, 0.03), (0.01, 0.0)] {
            let mut k = moving(t, 480, 8, 8);
            for at in (488..=1200).step_by(8) {
                let x = 0.48 + (at - 480) as f32 * 1e-3 * speed;
                // Switched on in the middle: fades in instead of jumping.
                let (now, lead) = (t + ms(at + 8), if at < 800 { 0.0 } else { 0.03 });
                let before = k.at(now).unwrap()[0];
                k.push(now, t + ms(at), pose(x, Q), lead);
                assert!((k.at(now).unwrap()[0] - before).abs() < 1e-5);
            }
            let x = 0.48 + 0.728 * speed;
            assert!((k.at(t + ms(1208)).unwrap()[0] - x - want).abs() < 1e-3);
        }
    }

    #[test]
    fn speed_is_learnt_alike_at_any_rate() {
        for step in [8, 12, 24] {
            let k = moving(Instant::now(), 48, step, 8);
            let v = k.0.unwrap().vel[0];
            assert!((v - 0.756).abs() < 1e-2, "{step}: {v}");
        }
    }

    #[test]
    fn rejumps_sign_flips_and_expiry() {
        let (t, mut k) = (Instant::now(), Track::default());
        let mut push = |at, p| k.push(t + ms(at), t + ms(at), p, 0.0);
        push(0, pose(0.0, Q));
        push(25, pose(0.0, [0.0, 0.0, 0.0, -1.0]));
        push(50, pose(0.0, Q));
        assert!((k.at(t + ms(55)).unwrap()[6] - 1.0).abs() < 1e-5);
        k.push(t + ms(75), t + ms(75), pose(3.0, Q), 0.0);
        assert_eq!(k.at(t + ms(85)).unwrap()[0], 3.0);
        assert!(k.at(t + ms(300)).is_none());
    }
}
