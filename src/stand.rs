//! VRChat remembers where each tracker sits on the avatar at the moment of its calibration, so
//! any measuring error of that moment stays until the next one. While the user holds their arms
//! out for it, the trackers therefore show an ideal upright pose below the HMD.
use crate::shape::Shape;
use crate::solve::{cross, V3};

/// Hands this far apart, as a share of the stature, and at most HAND_LOW m below the HMD and
/// HAND_HIGH m above it, are held out.
const OUT: f32 = 0.72;
const HAND_LOW: f32 = 0.45;
const HAND_HIGH: f32 = 0.10;
/// They are down again when closer than this.
const DOWN: f32 = 0.55;
/// Height of the HMD, as a share of the stature, of someone who stands upright.
const UPRIGHT: f32 = 0.88;
/// How long the arms have to be held out or down, s.
const HOLD: f32 = 0.4;
/// Time constant for moving to the ideal pose and back, s.
const BLEND: f32 = 0.12;

/// People stand with their toes turned out by about this much, degrees.
const TOES_OUT: f32 = 18.0;

pub type Joints = [Option<V3>; 23];

pub struct Stand {
    shape: Shape,
    on: bool,
    /// How long the arms say otherwise, s.
    held: f32,
    weight: f32,
}

/// Headset and controllers in room space, y up and x right of z.
pub struct Seen {
    pub hmd: V3,
    pub face: V3,
    pub hands: [Option<V3>; 2],
    pub floor: f32,
}

fn ideal(shape: &Shape, s: &Seen, h: f32) -> Option<(Joints, [V3; 4])> {
    let n = s.face[0].hypot(s.face[2]);
    if n < 0.3 {
        return None;
    }
    let front = [s.face[0] / n, 0.0, s.face[2] / n];
    let right = cross([0.0, 1.0, 0.0], front);
    let mut out = [None; 23];
    for (i, [side, up, back]) in shape.standing() {
        for (j, side) in [(i, -side), (i + 1, side)] {
            let mut p: V3 =
                std::array::from_fn(|a| s.hmd[a] + h * (side * right[a] - back * front[a]));
            p[1] = s.floor + h * up;
            out[j] = Some(p);
        }
    }
    let (sin, cos) = TOES_OUT.to_radians().sin_cos();
    let foot = |side: f32| std::array::from_fn(|a| cos * front[a] + side * sin * right[a]);
    Some((out, [front, front, foot(-1.0), foot(1.0)]))
}

impl Stand {
    pub fn new(shape: Shape) -> Self {
        Self {
            shape,
            on: false,
            held: 0.0,
            weight: 0.0,
        }
    }

    fn arms(&self, s: &Seen, h: f32) -> bool {
        let [Some(l), Some(r)] = s.hands else {
            return false;
        };
        let apart = (l[0] - r[0]).hypot(l[2] - r[2]);
        if self.on {
            return apart > DOWN * h;
        }
        let level = [l, r]
            .iter()
            .all(|p| (-HAND_LOW..HAND_HIGH).contains(&(p[1] - s.hmd[1])));
        apart > OUT * h && level && s.hmd[1] - s.floor > UPRIGHT * h
    }

    /// Moves `joints` and the directions of hips, chest and feet towards the ideal pose while the
    /// arms are held out. `h` is the stature. Returns how far, 0 to 1.
    pub fn step(
        &mut self,
        seen: Option<Seen>,
        h: f32,
        dt: f32,
        joints: &mut Vec<Option<V3>>,
        facing: &mut Option<[V3; 4]>,
    ) -> f32 {
        let Some((seen, (pose, ahead))) = seen.and_then(|s| {
            let i = ideal(&self.shape, &s, h)?;
            Some((s, i))
        }) else {
            *self = Self::new(self.shape);
            return 0.0;
        };
        self.held = if self.arms(&seen, h) == self.on {
            0.0
        } else {
            self.held + dt
        };
        if self.held > HOLD {
            (self.on, self.held) = (!self.on, 0.0);
        }
        self.weight += (dt / BLEND).min(1.0) * (f32::from(self.on) - self.weight);
        let w = self.weight;
        if w < 0.01 {
            return 0.0;
        }
        if joints.len() < pose.len() {
            if !self.on {
                return 0.0;
            }
            *joints = vec![None; pose.len()];
        }
        let mix = |a: V3, b: V3| -> V3 { std::array::from_fn(|i| a[i] + w * (b[i] - a[i])) };
        for (j, p) in joints.iter_mut().zip(pose) {
            *j = match (*j, p) {
                (Some(j), Some(p)) => Some(mix(j, p)),
                (None, p) if self.on => p,
                (j, _) => j,
            };
        }
        *facing = Some(facing.map_or(ahead, |f| std::array::from_fn(|i| mix(f[i], ahead[i]))));
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: f32 = 1.72;

    fn seen(hand: f32, y: f32) -> Option<Seen> {
        Some(Seen {
            hmd: [1.0, 1.62, 2.0],
            face: [0.0, -0.1, 1.0],
            hands: [-hand, hand].map(|x| Some([1.0 + x, y, 1.9])),
            floor: 0.0,
        })
    }

    fn run(s: &mut Stand, hand: f32, y: f32, secs: f32) -> (Vec<Option<V3>>, Option<[V3; 4]>) {
        let mut out = (vec![], None);
        for _ in 0..(secs * 80.0) as usize {
            out = (vec![Some([5.0, 0.5, 5.0]); 23], Some([[1.0, 0.0, 0.0]; 4]));
            s.step(seen(hand, y), H, 1.0 / 80.0, &mut out.0, &mut out.1);
        }
        out
    }

    #[test]
    fn arms_out_show_the_ideal_pose() {
        let mut s = Stand::new(Shape::default());
        // Arms down, then out, then down again.
        assert_eq!(run(&mut s, 0.3, 0.9, 2.0).0[11], Some([5.0, 0.5, 5.0]));
        let (j, f) = run(&mut s, 0.8, 1.38, 2.0);
        let (l, r) = (j[15].unwrap(), j[16].unwrap());
        assert!(l[0] < 1.0 && r[0] > 1.0 && (l[0] + r[0] - 2.0).abs() < 1e-2);
        let feet = [s.shape.ankle * H, 2.0 - s.shape.stand_ankle_back * H];
        assert!(
            (l[1] - feet[0]).abs() < 1e-2 && (l[2] - feet[1]).abs() < 0.03,
            "{l:?}"
        );
        let f = f.unwrap();
        assert!(f[..2].iter().all(|v| v[2] > 0.99));
        // Toes out: the left foot to the left.
        assert!(f[2][0] < -0.25 && f[3][0] > 0.25 && f[2][2] > 0.9);
        assert_eq!(run(&mut s, 0.3, 0.9, 3.0).0[11], Some([5.0, 0.5, 5.0]));
    }

    #[test]
    fn keeps_the_proportions_when_the_headset_is_gone() {
        let shape = Shape {
            ankle: 0.09,
            ..Default::default()
        };
        let mut s = Stand::new(shape);
        s.step(None, H, 0.1, &mut vec![], &mut None);
        let (j, _) = run(&mut s, 0.8, 1.38, 2.0);
        assert!((j[15].unwrap()[1] - 0.09 * H).abs() < 1e-2);
    }

    #[test]
    fn hands_held_high_or_in_front_do_not() {
        let mut s = Stand::new(Shape::default());
        assert_eq!(run(&mut s, 0.8, 2.0, 2.0).0[11], Some([5.0, 0.5, 5.0]));
        assert_eq!(run(&mut s, 0.4, 1.38, 2.0).0[11], Some([5.0, 0.5, 5.0]));
    }
}
