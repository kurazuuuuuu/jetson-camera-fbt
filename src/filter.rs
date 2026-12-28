//! One Euro filter (Casiez et al., 2012).
#[derive(Clone, Copy)]
pub struct OneEuro {
    min_cutoff: f32,
    beta: f32,
    state: Option<(f32, f32)>,
}

fn alpha(cutoff: f32, dt: f32) -> f32 {
    let r = std::f32::consts::TAU * cutoff * dt;
    r / (r + 1.0)
}

impl OneEuro {
    pub fn new(min_cutoff: f32, beta: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            state: None,
        }
    }

    pub fn reset(&mut self) {
        self.state = None;
    }

    /// `trust` (0 to 1) scales the cutoff: doubtful measurements move the output less.
    pub fn update(&mut self, x: f32, dt: f32, trust: f32) -> f32 {
        let Some((px, pd)) = self.state else {
            self.state = Some((x, 0.0));
            return x;
        };
        let dt = dt.clamp(1e-3, 0.2);
        let d = pd + alpha(1.0, dt) * ((x - px) / dt - pd);
        let y = px + alpha(trust * (self.min_cutoff + self.beta * d.abs()), dt) * (x - px);
        self.state = Some((y, d));
        y
    }
}

/// Drops detections that jump away for a frame or two, before they reach the filters.
#[derive(Clone, Copy, Default)]
pub struct Gate {
    /// Last accepted point and its age in seconds.
    good: Option<([f32; 3], f32)>,
    /// Rejected point of the previous frame, and for how long it has been moving credibly.
    odd: Option<([f32; 3], f32)>,
}

/// A joint seen moving credibly somewhere else for this long is really there. Detectors often
/// repeat a mistake for two or three frames.
const GATE_CONFIRM: f32 = 0.07;
/// Never hold a joint longer than this.
const GATE_HOLD: f32 = 0.12;

impl Gate {
    /// `p` is u, v in pixels plus a value that travels with them. `speed` is the fastest
    /// credible motion in pixels per second, `slack` the detector's normal noise in pixels.
    pub fn update(&mut self, p: [f32; 3], dt: f32, speed: f32, slack: f32) -> [f32; 3] {
        let near = |q: [f32; 3], t: f32| (p[0] - q[0]).hypot(p[1] - q[1]) < speed * t + slack;
        if let Some((good, age)) = &mut self.good {
            *age += dt;
            let seen = match self.odd {
                Some((q, t)) if near(q, dt) => t + dt,
                _ => 0.0,
            };
            if !near(*good, *age) && seen < GATE_CONFIRM && *age < GATE_HOLD {
                self.odd = Some((p, seen));
                return *good;
            }
        }
        *self = Self {
            good: Some((p, 0.0)),
            odd: None,
        };
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_drops_glitches_but_follows_real_moves() {
        let (mut g, dt) = (Gate::default(), 0.025);
        let mut at = |v: f32| g.update([600.0, v, 0.0], dt, 2000.0, 15.0)[1];
        // Recorded ankle: one frame 157 px off.
        assert_eq!([at(701.0), at(544.0), at(698.0)], [701.0, 701.0, 698.0]);
        // The same mistake three times in a row is still dropped.
        assert_eq!(
            [at(500.0), at(501.0), at(502.0), at(699.0)],
            [698.0, 698.0, 698.0, 699.0]
        );
        // A jump that persists is accepted.
        assert_eq!(
            [at(500.0), at(495.0), at(490.0), at(485.0)],
            [699.0, 699.0, 699.0, 485.0]
        );
    }

    #[test]
    fn suppresses_jitter_and_converges() {
        let mut f = OneEuro::new(1.0, 0.0);
        let mut last = 0.0;
        for i in 0..200 {
            last = f.update(1.0 + if i % 2 == 0 { 0.01 } else { -0.01 }, 1.0 / 30.0, 1.0);
        }
        assert!((last - 1.0).abs() < 0.002);
    }
}
