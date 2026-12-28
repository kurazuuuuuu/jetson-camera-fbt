//! VRChat OSC trackers: metres and Euler degrees in Unity space.
use crate::solve::{cross, mid, sub, unit, V3};
use std::net::UdpSocket;

pub struct Tracker {
    pub id: &'static str,
    pub pos: V3,
    pub rot: Option<V3>,
}

/// Unity Euler angles (applied Z, X, Y) for the orthonormal frame closest to right/up.
fn euler(right: V3, up: V3) -> Option<V3> {
    let r = unit(right)?;
    let f = unit(cross(r, up))?;
    let u = cross(f, r);
    Some(
        [
            (-f[1]).clamp(-1.0, 1.0).asin(),
            f[0].atan2(f[2]),
            r[1].atan2(u[1]),
        ]
        .map(f32::to_degrees),
    )
}

/// Rotation of a limb pointing along `up`, its right side as close to `right` as possible. None
/// if the two are nearly parallel, which leaves the turn about the limb undefined.
fn limb(right: V3, up: V3) -> Option<V3> {
    let (right, up) = (unit(right)?, unit(up)?);
    let along = (0..3).map(|i| right[i] * up[i]).sum::<f32>();
    if along.abs() > 0.9 {
        return None;
    }
    euler(std::array::from_fn(|i| right[i] - along * up[i]), up)
}

/// `p` holds room-space joints; None where the joint is not visible. `facing` is where hips,
/// chest and feet point, if that is known better than from their joints.
pub fn trackers(p: &[Option<V3>], facing: Option<[V3; 4]>) -> Vec<Tracker> {
    let mut out = vec![];
    let mut push = |id, pos: Option<V3>, rot: Option<V3>| {
        if let Some(pos) = pos {
            out.push(Tracker { id, pos, rot });
        }
    };
    let pair = |a: usize, b: usize| Some((p[a]?, p[b]?));
    let hips = pair(11, 12);
    let shoulders = pair(5, 6);
    let up = shoulders
        .zip(hips)
        .map(|(s, h)| sub(mid(s.0, s.1), mid(h.0, h.1)));
    let across = |lr: Option<(V3, V3)>, i: usize| {
        let (l, r) = lr?;
        Some(facing.map_or(sub(r, l), |f| cross([0.0, 1.0, 0.0], f[i])))
    };
    let torso = |lr, i| across(lr, i).zip(up).and_then(|(right, u)| euler(right, u));
    push("head", pair(3, 4).map(|(l, r)| mid(l, r)), None);
    push("1", hips.map(|(l, r)| mid(l, r)), torso(hips, 0));
    push("2", shoulders.map(|(l, r)| mid(l, r)), torso(shoulders, 1));
    let foot = |side: usize| {
        let toe = 17 + 3 * side;
        let seen = pair(toe, toe + 1).zip(p[toe + 2]);
        facing
            .map(|f| f[2 + side])
            .or(seen.map(|((b, s), heel)| sub(mid(b, s), heel)))
    };
    for (side, id) in ["3", "4"].into_iter().enumerate() {
        let rot = foot(side).and_then(|fwd| {
            // Yaw and pitch only: the toe-to-toe baseline is too short for a stable roll.
            euler(
                cross([0.0, 1.0, 0.0], fwd),
                cross(fwd, cross([0.0, 1.0, 0.0], fwd)),
            )
        });
        push(id, p[15 + side], rot);
    }
    // As if strapped to the shin, facing between the hips and the foot, as a knee does.
    for (side, id) in ["5", "6"].into_iter().enumerate() {
        let (knee, ankle) = (13 + side, 15 + side);
        let foot = foot(side).and_then(|f| unit(cross([0.0, 1.0, 0.0], f)));
        let rot = across(hips, 0)
            .and_then(unit)
            .zip(pair(knee, ankle))
            .and_then(|(right, (k, a))| limb(foot.map_or(right, |f| mid(right, f)), sub(k, a)));
        push(id, p[knee], rot);
    }
    for (id, elbow) in [("7", 7), ("8", 8)] {
        push(id, p[elbow], None);
    }
    out
}

fn message(addr: &str, v: V3) -> Vec<u8> {
    let mut m = Vec::with_capacity(64);
    for s in [addr, ",fff"] {
        m.extend_from_slice(s.as_bytes());
        m.resize((m.len() / 4 + 1) * 4, 0);
    }
    for x in v {
        m.extend_from_slice(&x.to_be_bytes());
    }
    m
}

pub struct Sender {
    sock: UdpSocket,
}

impl Sender {
    pub fn new(dest: &str) -> std::io::Result<Self> {
        let sock = UdpSocket::bind("0.0.0.0:0")?;
        sock.connect(dest)?;
        Ok(Self { sock })
    }

    pub fn send(&self, ts: &[Tracker]) {
        for t in ts {
            // UDP: a missing receiver is not an error worth stopping for.
            let _ = self.sock.send(&message(
                &format!("/tracking/trackers/{}/position", t.id),
                t.pos,
            ));
            if let Some(r) = t.rot {
                let _ = self.sock.send(&message(
                    &format!("/tracking/trackers/{}/rotation", t.id),
                    r,
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osc_layout() {
        let m = message("/abc", [1.0, 0.0, 0.0]);
        assert_eq!(&m[..16], b"/abc\0\0\0\0,fff\0\0\0\0");
        assert_eq!(m.len(), 28);
        assert_eq!(&m[16..20], &[0x3f, 0x80, 0, 0]);
    }

    #[test]
    fn knees_turn_with_hips_and_shin() {
        let mut p = vec![None; 23];
        // Facing +z; the left shin leans 30 deg forward, knee over the toes.
        let (s, c) = 30f32.to_radians().sin_cos();
        p[11] = Some([-0.1, 0.9, 0.0]);
        p[12] = Some([0.1, 0.9, 0.0]);
        p[15] = Some([-0.1, 0.1, 0.0]);
        p[13] = Some([-0.1, 0.1 + 0.4 * c, 0.4 * s]);
        let knee = |f| {
            trackers(&p, f)
                .into_iter()
                .find(|t| t.id == "5")
                .unwrap()
                .rot
                .unwrap()
        };
        let near = |a: V3, b: V3| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-2);
        assert!(near(knee(None), [30.0, 0.0, 0.0]), "{:?}", knee(None));
        assert!(near(knee(Some([[0.0, 0.0, 1.0]; 4])), [30.0, 0.0, 0.0]));
    }

    #[test]
    fn euler_axes() {
        let near = |a: V3, b: V3| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3);
        assert!(near(
            euler([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap(),
            [0.0; 3]
        ));
        // Facing +x (yaw 90): right is -z.
        assert!(near(
            euler([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]).unwrap(),
            [0.0, 90.0, 0.0]
        ));
        // Leaning forward 30 deg is positive x rotation in Unity.
        let (s, c) = 30f32.to_radians().sin_cos();
        assert!(near(
            euler([1.0, 0.0, 0.0], [0.0, c, s]).unwrap(),
            [30.0, 0.0, 0.0]
        ));
    }
}
