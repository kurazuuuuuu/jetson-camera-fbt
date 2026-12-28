//! Pictures that belong to a recording. They show the user's room, so they stay in memory and are
//! gone after a restart of the machine at the latest.
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

pub const PLACE: &str = "/dev/shm/fbt";

pub struct Pictures {
    dir: PathBuf,
    /// Bytes.
    room: usize,
}

/// What to say if there are pictures. They take memory and show the user's room, so nobody should
/// have to remember them.
pub fn left(place: &Path) -> Option<String> {
    let (used, place) = (used(place), place.display());
    (used > 0).then(|| {
        let mb = used.div_ceil(1_000_000);
        format!("{mb} MB of recorded pictures are in {place}; delete them with: rm -r {place}")
    })
}

/// Size of all pictures, bytes.
fn used(place: &Path) -> usize {
    let list = |p: &Path| std::fs::read_dir(p).into_iter().flatten().flatten();
    list(place)
        .flat_map(|d| list(&d.path()))
        .filter_map(|f| f.metadata().ok())
        .map(|m| m.len() as usize)
        .sum()
}

impl Pictures {
    /// For the recording `name`; all pictures in `place` together may take `max` bytes.
    pub fn new(place: &Path, name: &str, max: usize) -> Self {
        Self {
            dir: place.join(name),
            room: max.saturating_sub(used(place)),
        }
    }

    pub fn keep(&mut self, frame: usize, jpeg: &[u8]) {
        if self.room >= jpeg.len() {
            self.room -= jpeg.len();
            if let Err(e) = self.write(frame, jpeg) {
                eprintln!("keeping pictures stopped: {e}");
                self.room = 0;
            }
        } else if self.room > 0 {
            eprintln!("keeping pictures stopped: limit reached");
            self.room = 0;
        }
    }

    /// Makes the folder too: a run without pictures leaves none.
    fn write(&self, frame: usize, jpeg: &[u8]) -> std::io::Result<()> {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&self.dir)?;
        std::fs::write(self.dir.join(format!("{frame}.jpg")), jpeg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_recordings_share_the_limit() {
        let place = std::env::temp_dir().join(format!("fbt-{}-pictures", std::process::id()));
        let mut a = Pictures::new(&place, "a", 100);
        // Nobody was in the picture yet.
        assert!(!place.exists() && left(&place).is_none());
        a.keep(0, &[0; 40]);
        assert!(left(&place).unwrap().starts_with("1 MB "));
        // Started again, with the rest of the room.
        let mut b = Pictures::new(&place, "b", 100);
        b.keep(7, &[0; 50]);
        b.keep(8, &[0; 50]);
        b.keep(9, &[0; 1]);
        let there = |p: &str| place.join(p).exists();
        assert!(there("a/0.jpg") && there("b/7.jpg") && !there("b/8.jpg") && !there("b/9.jpg"));
        std::fs::remove_dir_all(&place).unwrap();
    }
}
