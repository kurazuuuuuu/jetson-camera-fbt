//! Body proportions, as shares of the stature. The built-in ones are averages from the literature
//! (Drillis & Contini) or rough estimates. Whoever knows better writes `name=value` lines into
//! `body.conf` next to the settings; that file stays out of the repository.

macro_rules! shape {
    ($($(#[$doc:meta])* $name:ident = $value:expr,)*) => {
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct Shape {
            $($(#[$doc])* pub $name: f32,)*
        }

        impl Default for Shape {
            fn default() -> Self {
                Self { $($name: $value,)* }
            }
        }

        impl Shape {
            pub fn field(&mut self, name: &str) -> Option<&mut f32> {
                match name {
                    $(stringify!($name) => Some(&mut self.$name),)*
                    _ => None,
                }
            }

            pub fn values(&self) -> Vec<(&'static str, f32)> {
                vec![$((stringify!($name), self.$name),)*]
            }
        }
    };
}

shape! {
    upper_arm = 0.186,
    forearm = 0.146,
    thigh = 0.245,
    shin = 0.246,
    /// Shoulder to hip.
    torso = 0.288,
    /// From the left to the right one.
    shoulders = 0.21,
    hips = 0.11,
    /// Height of the ankle.
    ankle = 0.045,
    /// From the HMD to the middle of the shoulders.
    head = 0.143,
    /// Someone standing upright as this program sees them, for `stand`: heights above the floor,
    /// distances behind the HMD, and half the distance between the knees and between the ankles.
    /// Averages of real recordings are better here than anatomy.
    stand_shoulder_up = 0.818,
    stand_hip_up = 0.530,
    stand_knee_up = 0.290,
    stand_shoulder_back = 0.075,
    stand_hip_back = 0.075,
    stand_knee_back = 0.090,
    stand_ankle_back = 0.110,
    stand_knee_side = 0.055,
    stand_ankle_side = 0.055,
}

impl Shape {
    /// Lines that are not understood are an error: a typing mistake would go unnoticed otherwise.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut s = Self::default();
        for l in text.lines().map(str::trim) {
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            let (name, value) = l.split_once('=').ok_or(format!("not name=value: {l}"))?;
            let slot = s
                .field(name.trim())
                .ok_or(format!("unknown name: {name}"))?;
            *slot = value
                .trim()
                .parse()
                .ok()
                .filter(|v| (0.0..1.0).contains(v))
                .ok_or(format!("not a share of the stature: {l}"))?;
        }
        Ok(s)
    }

    /// Joints as `legs` numbers them, and their distance.
    pub fn bones(&self) -> [(usize, usize, f32); 12] {
        [
            (0, 2, self.upper_arm),
            (1, 3, self.upper_arm),
            (2, 4, self.forearm),
            (3, 5, self.forearm),
            (6, 8, self.thigh),
            (7, 9, self.thigh),
            (8, 10, self.shin),
            (9, 11, self.shin),
            (0, 6, self.torso),
            (1, 7, self.torso),
            (0, 1, self.shoulders),
            (6, 7, self.hips),
        ]
    }

    /// Left joints of someone standing upright: half the distance between left and right, height
    /// above the floor, and distance behind the HMD.
    pub fn standing(&self) -> [(usize, [f32; 3]); 5] {
        let (up, back) = (self.stand_shoulder_up, self.stand_shoulder_back);
        let half = self.shoulders / 2.0;
        [
            (5, [half, up, back]),
            (7, [half + self.upper_arm, up, back]),
            (
                11,
                [self.hips / 2.0, self.stand_hip_up, self.stand_hip_back],
            ),
            (
                13,
                [
                    self.stand_knee_side,
                    self.stand_knee_up,
                    self.stand_knee_back,
                ],
            ),
            (
                15,
                [self.stand_ankle_side, self.ankle, self.stand_ankle_back],
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_file_and_rejects_mistakes() {
        assert_eq!(Shape::parse("").unwrap(), Shape::default());
        let s = Shape::parse("# mine\nthigh = 0.24\n\nshin=0.23\n").unwrap();
        assert_eq!((s.thigh, s.shin, s.hips), (0.24, 0.23, 0.11));
        for bad in ["thihg=0.24", "thigh=24", "thigh=x", "thigh 0.24"] {
            assert!(Shape::parse(bad).is_err(), "{bad}");
        }
    }
}
