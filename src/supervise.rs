//! Starts the tracker as a child process, watches it and starts it again when it fails.
//!
//! An inference that hangs in the NVDLA cannot be ended from inside the program: the driver never
//! returns. Only a new process helps, so the watching has to happen in another one. The child
//! reports over a pipe whenever it got something done. Silence means that it hangs.
use anyhow::{Context, Result};
use std::io::{Read, Write};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const CHILD: &str = "FBT_SUPERVISED";
/// Set for every start after the first.
const AGAIN: &str = "FBT_STARTED_AGAIN";
/// Sign of life. Some of NVIDIA's libraries print to the same pipe, but never this.
const BEAT: u8 = 6;
/// The same after a picture went all the way through.
const DONE: u8 = 5;
/// Loading the networks takes up to a minute if the disk cache is cold.
const LOADING: Duration = Duration::from_secs(240);
/// Longer than anything the running tracker waits for, such as a camera that is plugged in again.
const SILENT: Duration = Duration::from_secs(15);
/// For ending an inference and closing the camera.
const STOPPING: Duration = Duration::from_secs(12);
/// A round of watching takes a tenth of a second.
const PAUSED: Duration = Duration::from_secs(2);
/// Between two starts; the last one repeats.
const PAUSES: [u64; 5] = [1, 2, 5, 15, 30];
/// Without having run at all in between: then the setup is wrong, not the luck.
const FAILED_STARTS: usize = 4;
/// After this the next failure counts as the first one.
const STABLE: Duration = Duration::from_secs(300);

/// Set by SIGINT, SIGTERM and SIGHUP. Ending the process in the middle of an inference can leave an
/// NVDLA core hanging, so the tracker finishes first. A second Ctrl-C ends it at once. Other signals
/// may come twice without anybody being impatient: from a closing terminal, or from `pkill`, which
/// reaches the child directly and through its parent.
static STOP: AtomicBool = AtomicBool::new(false);
static FORCE: AtomicBool = AtomicBool::new(false);
static WATCHING: AtomicBool = AtomicBool::new(false);
/// Whether this is the child, which leaves forcing to its parent.
static WATCHED: AtomicBool = AtomicBool::new(false);
/// Whether there may be an inference to finish. Before that, a signal ends the process at once.
static BUSY: AtomicBool = AtomicBool::new(false);
/// Milliseconds from START to the first Ctrl-C, or 0.
static PRESSED: AtomicU64 = AtomicU64::new(0);
static START: OnceLock<Instant> = OnceLock::new();
/// `timeout` and some shells send the same Ctrl-C twice, but nobody presses it this fast.
const ONE_PRESS: u64 = 300;

extern "C" {
    fn signal(sig: i32, handler: usize) -> usize;
    fn raise(sig: i32) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn prctl(option: i32, ...) -> i32;
    fn getppid() -> i32;
    fn _exit(code: i32) -> !;
}

const SIG_IGN: usize = 1;
const SIGHUP: i32 = 1;
const SIGINT: i32 = 2;
const SIGKILL: i32 = 9;
const SIGTERM: i32 = 15;
#[cfg(target_os = "linux")]
const PR_SET_PDEATHSIG: i32 = 1;

pub fn stopping() -> bool {
    STOP.load(Relaxed)
}

pub fn stop_on_signals() {
    extern "C" fn stop(sig: i32) {
        STOP.store(true, Relaxed);
        let watching = WATCHING.load(Relaxed);
        if !watching && !BUSY.load(Relaxed) {
            // SAFETY: may be called from a signal handler.
            unsafe { _exit(if WATCHED.load(Relaxed) { 0 } else { 128 + sig }) };
        }
        if sig != SIGINT || WATCHED.load(Relaxed) {
            return;
        }
        let now = START.get().map_or(0, |s| s.elapsed().as_millis() as u64);
        let first = PRESSED.load(Relaxed);
        if first == 0 {
            PRESSED.store(now.max(1), Relaxed);
        } else if now > first + ONE_PRESS {
            FORCE.store(true, Relaxed);
            if !watching {
                // SAFETY: both functions may be called from a signal handler.
                unsafe {
                    signal(sig, 0);
                    raise(sig);
                }
            }
        }
    }
    START.get_or_init(Instant::now);
    for sig in [SIGHUP, SIGINT, SIGTERM] {
        // SAFETY: the handler only touches atomics.
        unsafe {
            // nohup makes a process ignore the end of its terminal; leave it so.
            if signal(sig, stop as extern "C" fn(i32) as usize) == SIG_IGN && sig == SIGHUP {
                signal(sig, SIG_IGN);
            }
        }
    }
}

/// From now on the process must not end in the middle of what it does.
pub fn must_finish() {
    BUSY.store(true, Relaxed);
}

static REPORT: Mutex<Option<std::io::Stdout>> = Mutex::new(None);
static LAST: Mutex<Option<Instant>> = Mutex::new(None);

/// Whether this process is the child. It then follows its parent into the grave, on Linux.
pub fn supervised() -> bool {
    let Ok(parent) = std::env::var(CHILD) else {
        return false;
    };
    WATCHED.store(true, Relaxed);
    // SAFETY: plain system calls.
    unsafe {
        #[cfg(target_os = "linux")]
        prctl(PR_SET_PDEATHSIG, SIGTERM);
        // It may have died before that.
        if getppid().to_string() != parent {
            STOP.store(true, Relaxed);
        }
    }
    *REPORT.lock().unwrap() = Some(std::io::stdout());
    true
}

/// Where to write a new file or directory. After a failure the arguments are the same as before, and
/// what the last run wrote must survive.
pub fn output(p: &Path) -> PathBuf {
    if std::env::var_os(AGAIN).is_none() {
        return p.into();
    }
    unused(p)
}

fn unused(p: &Path) -> PathBuf {
    let stem = p.file_stem().unwrap_or_default().to_string_lossy();
    let ext = p
        .extension()
        .map_or(String::new(), |e| format!(".{}", e.to_string_lossy()));
    (2..)
        .map(|n| p.with_file_name(format!("{stem}-{n}{ext}")))
        .find(|p| !p.exists())
        .expect("endless")
}

/// Tells the parent that something was done. Cheap enough to call for every picture.
pub fn alive() {
    let mut last = LAST.lock().unwrap();
    if last.is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
        return;
    }
    *last = Some(Instant::now());
    report(BEAT);
}

/// Tells the parent that a picture went all the way through. Only the first time matters.
pub fn worked() {
    static TOLD: AtomicBool = AtomicBool::new(false);
    if !TOLD.swap(true, Relaxed) {
        report(DONE);
    }
}

fn report(what: u8) {
    if let Some(out) = &mut *REPORT.lock().unwrap() {
        let _ = out.write_all(&[what]).and_then(|_| out.flush());
    }
}

struct Limits {
    loading: Duration,
    silent: Duration,
    stopping: Duration,
    pauses: &'static [u64],
}

const LIMITS: Limits = Limits {
    loading: LOADING,
    silent: SILENT,
    stopping: STOPPING,
    pauses: &PAUSES,
};

/// Runs this program again as a child until it ends by itself or a signal asks for the end.
pub fn run() -> Result<()> {
    let exe = std::env::current_exe().context("own path")?;
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    watch(&LIMITS, || {
        let mut c = Command::new(&exe);
        c.args(&args);
        c
    })
}

fn watch(limits: &Limits, command: impl Fn() -> Command) -> Result<()> {
    WATCHING.store(true, Relaxed);
    let (mut failures, mut never_ran) = (0, 0);
    let mut again = false;
    loop {
        let started = Instant::now();
        let mut c = command();
        if again {
            c.env(AGAIN, "1");
        }
        again = true;
        let (how, ran) = once(limits, c)?;
        if stopping() {
            return Ok(());
        }
        let why = match how {
            End::Exit(s) if s.success() => return Ok(()),
            End::Exit(s) => match s.signal() {
                Some(n) => format!("ended by signal {n}"),
                None => format!("failed with code {}", s.code().unwrap_or(-1)),
            },
            End::Hung => "stopped responding".into(),
            End::NotStarted(e) => format!("could not be started: {e}"),
        };
        never_ran = if ran { 0 } else { never_ran + 1 };
        if started.elapsed() > STABLE {
            failures = 0;
        }
        if never_ran >= FAILED_STARTS {
            anyhow::bail!(
                "the tracker {why}; giving up after {never_ran} starts without a picture"
            );
        }
        let pause = limits.pauses[failures.min(limits.pauses.len() - 1)];
        failures += 1;
        eprintln!("the tracker {why}; starting it again in {pause} s");
        let until = Instant::now() + Duration::from_secs(pause);
        while Instant::now() < until {
            if stopping() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

enum End {
    Exit(ExitStatus),
    Hung,
    NotStarted(std::io::Error),
}

/// One life of the child, and whether it got any picture done.
fn once(limits: &Limits, mut c: Command) -> Result<(End, bool)> {
    let child = c
        .env(CHILD, std::process::id().to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        // Ctrl-C reaches the parent only, which passes it on once.
        .process_group(0)
        .spawn();
    // A build may be replacing the program at this moment, so this counts as a failed start.
    let mut child = match child {
        Ok(c) => c,
        Err(e) => return Ok((End::NotStarted(e), false)),
    };
    let beats = listen(child.stdout.take().expect("piped"));
    let (mut loaded, mut ran) = (false, false);
    let mut last = Instant::now();
    let mut round = Instant::now();
    loop {
        // This process itself was paused, so it cannot tell yet how the child is.
        if round.elapsed() > PAUSED {
            last = Instant::now();
        }
        round = Instant::now();
        match beats.recv_timeout(Duration::from_millis(100)) {
            Ok(done) => {
                loaded = true;
                ran |= done;
                last = Instant::now();
            }
            // It closed the pipe, so it is ending.
            Err(RecvTimeoutError::Disconnected) => std::thread::sleep(Duration::from_millis(20)),
            Err(RecvTimeoutError::Timeout) => {}
        }
        if let Some(s) = child.try_wait()? {
            return Ok((End::Exit(s), ran));
        }
        let limit = if loaded {
            limits.silent
        } else {
            limits.loading
        };
        if stopping() || last.elapsed() > limit {
            let hung = !stopping();
            if hung {
                eprintln!("the tracker gave no sign of life for {} s", limit.as_secs());
            }
            let s = end(&mut child, limits.stopping)?;
            return Ok((if hung { End::Hung } else { End::Exit(s) }, ran));
        }
    }
}

/// Signs of life, and whether they report a finished picture.
fn listen(mut out: ChildStdout) -> Receiver<bool> {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let mut buf = [0; 64];
        while let Ok(n @ 1..) = out.read(&mut buf) {
            let (beats, text): (Vec<u8>, Vec<u8>) =
                buf[..n].iter().partition(|b| [BEAT, DONE].contains(b));
            let _ = std::io::stderr().write_all(&text);
            if !beats.is_empty() && tx.send(beats.contains(&DONE)).is_err() {
                return;
            }
        }
    });
    rx
}

/// Asks the child to end, and forces it if it does not.
fn end(child: &mut Child, patience: Duration) -> Result<ExitStatus> {
    let pid = child.id() as i32;
    // SAFETY: the child was not waited for yet, so the number still belongs to it.
    unsafe { kill(pid, SIGTERM) };
    let asked = Instant::now();
    loop {
        if let Some(s) = child.try_wait()? {
            return Ok(s);
        }
        if asked.elapsed() > patience || FORCE.load(Relaxed) {
            // SAFETY: as above.
            unsafe { kill(pid, SIGKILL) };
            eprintln!("the tracker does not end by itself; forcing it");
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    // A driver can hold on to it even now. Starting another one would not work as long as this one
    // has the camera, but whoever wants to stop should not have to wait for ever.
    let forced = Instant::now();
    loop {
        if let Some(s) = child.try_wait()? {
            return Ok(s);
        }
        if stopping() && forced.elapsed() > patience {
            anyhow::bail!("the tracker (process {pid}) is stuck in a driver");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FAST: Limits = Limits {
        loading: Duration::from_millis(1500),
        silent: Duration::from_millis(700),
        stopping: Duration::from_millis(500),
        pauses: &[0],
    };

    fn sh(script: &str) -> Command {
        let mut c = Command::new("sh");
        c.args(["-c", script]);
        c
    }

    /// Runs `script`, which can count its starts in the file $N; returns how many there were.
    fn starts(name: &str, script: &str) -> (Result<()>, usize) {
        let n = std::env::temp_dir().join(format!("fbt-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&n);
        let script = format!("echo >> {0}; N=$(wc -l < {0}); {script}", n.display());
        let r = watch(&FAST, || sh(&script));
        let count = std::fs::read_to_string(&n).unwrap().lines().count();
        std::fs::remove_file(&n).unwrap();
        (r, count)
    }

    /// Not a test: the child of the next one.
    #[test]
    #[ignore]
    fn child() {
        if std::env::var_os(CHILD).is_none() {
            return;
        }
        stop_on_signals();
        assert!(supervised());
        must_finish();
        alive();
        while !stopping() {
            std::thread::sleep(Duration::from_millis(5));
        }
        // The rest of an inference.
        std::thread::sleep(Duration::from_millis(400));
        if let Some(p) = std::env::var_os("FBT_TEST_MARK") {
            std::fs::write(p, "finished").unwrap();
        }
        std::process::exit(42);
    }

    #[test]
    fn finishes_even_if_asked_repeatedly() {
        for sigs in [[SIGTERM, SIGTERM], [SIGHUP, SIGHUP], [SIGINT, SIGINT]] {
            let mut c = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "supervise::tests::child",
                    "--ignored",
                    "--nocapture",
                ])
                .env(CHILD, std::process::id().to_string())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let beats = listen(c.stdout.take().unwrap());
            beats.recv_timeout(Duration::from_secs(10)).unwrap();
            for s in sigs {
                // SAFETY: the child was not waited for yet.
                unsafe { kill(c.id() as i32, s) };
                std::thread::sleep(Duration::from_millis(100));
            }
            assert_eq!(c.wait().unwrap().code(), Some(42));
        }
    }

    /// Not a test: the parent of `child` for the next one.
    #[test]
    #[ignore]
    fn parent() {
        if std::env::var_os("FBT_TEST_MARK").is_none() {
            return;
        }
        stop_on_signals();
        let r = watch(&LIMITS, || {
            let mut c = Command::new(std::env::current_exe().unwrap());
            c.args([
                "--exact",
                "supervise::tests::child",
                "--ignored",
                "--nocapture",
            ]);
            c
        });
        std::process::exit(if r.is_ok() { 7 } else { 8 });
    }

    #[test]
    fn a_stop_reaches_the_child_and_lets_it_finish() {
        // Pauses in milliseconds before each signal. The last ones are two real presses.
        let cases: [(&[(u64, i32)], bool); 6] = [
            (&[(0, SIGTERM)], true),
            (&[(0, SIGHUP), (20, SIGHUP)], true),
            (&[(0, SIGTERM), (150, SIGINT)], true),
            (&[(0, SIGINT), (20, SIGINT)], true),
            // The parent is gone, and the child follows.
            (&[(0, SIGKILL)], true),
            (&[(0, SIGINT), (330, SIGINT)], false),
        ];
        for (k, (signals, finishes)) in cases.into_iter().enumerate() {
            if signals[0].1 == SIGKILL && !cfg!(target_os = "linux") {
                continue;
            }
            let mark = std::env::temp_dir().join(format!("fbt-{}-mark{k}", std::process::id()));
            let _ = std::fs::remove_file(&mark);
            let mut c = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "supervise::tests::parent",
                    "--ignored",
                    "--nocapture",
                ])
                .env("FBT_TEST_MARK", &mark)
                .stdout(Stdio::null())
                .spawn()
                .unwrap();
            // Until the child runs.
            std::thread::sleep(Duration::from_millis(700));
            for (pause, s) in signals {
                std::thread::sleep(Duration::from_millis(*pause));
                // SAFETY: the process was not waited for yet.
                unsafe { kill(c.id() as i32, *s) };
            }
            let code = c.wait().unwrap().code();
            assert_eq!(code, (signals[0].1 != SIGKILL).then_some(7), "case {k}");
            std::thread::sleep(Duration::from_millis(700));
            assert_eq!(mark.exists(), finishes, "case {k}");
            let _ = std::fs::remove_file(&mark);
        }
    }

    #[test]
    fn a_child_knows_that_it_was_started_again() {
        let (r, n) = starts(
            "again",
            "printf '\\005'; [ $N = 1 ] && [ -z \"$FBT_STARTED_AGAIN\" ] && exit 1; [ $N = 2 ] && [ -n \"$FBT_STARTED_AGAIN\" ]",
        );
        assert!(r.is_ok() && n == 2, "{n}");
    }

    #[test]
    fn gives_up_if_it_hangs_in_every_first_picture() {
        let (r, n) = starts("wedged", "printf '\\006'; exec sleep 9");
        assert!(r.is_err() && n == FAILED_STARTS, "{n}");
    }

    #[test]
    fn keeps_what_was_written_before_a_restart() {
        let p = std::env::temp_dir().join(format!("fbt-{}-rec.txt", std::process::id()));
        std::fs::write(&p, "").unwrap();
        assert_eq!(output(&p), p);
        let second = unused(&p);
        assert!(second != p && second.to_string_lossy().ends_with("-rec-2.txt"));
        std::fs::write(&second, "").unwrap();
        assert!(unused(&p).to_string_lossy().ends_with("-rec-3.txt"));
        for f in [p, second] {
            std::fs::remove_file(f).unwrap();
        }
    }

    #[test]
    fn a_program_that_is_missing_counts_as_a_failed_start() {
        let e = watch(&FAST, || Command::new("/nonexistent/fbt")).unwrap_err();
        assert!(e.to_string().contains("could not be started"), "{e}");
    }

    #[test]
    fn ends_with_the_child() {
        let (r, n) = starts("ok", "printf '\\005'; exit 0");
        assert!(r.is_ok() && n == 1);
    }

    #[test]
    fn starts_again_after_a_crash() {
        let (r, n) = starts(
            "crash",
            "printf '\\005'; [ $N -ge 3 ] || kill -KILL $$; exit 0",
        );
        assert!(r.is_ok() && n == 3, "{n}");
    }

    #[test]
    fn starts_again_after_a_hang() {
        // Ignores the polite signal, like a process stuck in a driver.
        let (r, n) = starts(
            "hang",
            "trap '' TERM; printf '\\005'; [ $N -ge 2 ] || while :; do sleep 0.1; done",
        );
        assert!(r.is_ok() && n == 2, "{n}");
    }

    #[test]
    fn gives_up_if_it_never_works() {
        let (r, n) = starts("broken", "exit 1");
        assert!(r.is_err() && n == FAILED_STARTS, "{n}");
    }

    #[test]
    fn does_not_mind_slow_loading() {
        let (r, n) = starts("slow", "echo loading.; sleep 1; printf '\\005'; exit 0");
        assert!(r.is_ok() && n == 1, "{n}");
    }
}
