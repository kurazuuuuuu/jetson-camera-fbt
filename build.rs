use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=shim");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    assert_eq!(arch, "aarch64", "fbt supports arm64 only");
    let jetson = env::var_os("CARGO_FEATURE_JETSON").is_some();

    name_program();
    // Naming the program needs this script after every change in src/, but compiling the rest takes
    // half a minute. cargo keeps a separate OUT_DIR for each choice of features.
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let (stamp, now) = (out.join("shim.stamp"), sum(&["build.rs", "shim"]));
    if std::fs::read_to_string(&stamp).is_ok_and(|s| s == now) {
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-lib=static=fbt_shim");
        println!("cargo:rustc-link-lib=static=fbt_head");
        let mac = env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos";
        let cpp = if mac { "c++" } else { "stdc++" };
        println!("cargo:rustc-link-lib=dylib={cpp}");
    } else {
        compile(jetson);
        std::fs::write(&stamp, now).unwrap();
    }

    if jetson {
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu/tegra");
        println!("cargo:rustc-link-lib=dylib=nvbufsurface");
        println!("cargo:rustc-link-lib=dylib=dl");
    }
    println!("cargo:rustc-link-lib=dylib=jpeg");
    if jetson {
        // The -dev symlink is not installed system-wide, so link the runtime soname.
        println!("cargo:rustc-link-arg=-l:libnvinfer.so.8");
        println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/local/cuda/lib64");
    }
}

/// Tells the program its own commit and a checksum of `src/`, which recordings mention.
fn name_program() {
    println!("cargo:rerun-if-changed=src");
    // Changes with every commit.
    if Path::new(".git/logs/HEAD").exists() {
        println!("cargo:rerun-if-changed=.git/logs/HEAD");
    }
    let commit = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok());
    let commit = commit.as_deref().map_or("unknown", str::trim);
    println!("cargo:rustc-env=FBT_COMMIT={commit}");
    println!("cargo:rustc-env=FBT_SOURCE={}", sum(&["src"]));
}

/// Checksum (FNV-1a) of files, and of the files directly in directories.
fn sum(paths: &[&str]) -> String {
    let mut files = vec![];
    for p in paths.iter().map(Path::new) {
        if p.is_dir() {
            files.extend(p.read_dir().unwrap().map(|f| f.unwrap().path()));
        } else {
            files.push(p.into());
        }
    }
    files.sort();
    let bytes = files.iter().flat_map(|f| {
        let name = f.to_string_lossy().into_owned().into_bytes();
        name.into_iter().chain(std::fs::read(f).unwrap())
    });
    let sum = bytes.fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{sum:016x}")
}

fn compile(jetson: bool) {
    let mut cpp = cc::Build::new();
    cpp.cpp(true).std("c++14").file("shim/jpeg.cpp");
    if jetson {
        cpp.file("shim/trt.cpp")
            .file("shim/nvjpg.cpp")
            .object(crop())
            .include("/usr/src/jetson_multimedia_api/include")
            .include("third_party/nvinfer/usr/include/aarch64-linux-gnu")
            .include("/usr/local/cuda/include")
            .flag("-Wno-deprecated-declarations");
    } else {
        cpp.file("shim/no_jetson.cpp");
    }
    cpp.compile("fbt_shim");
    cc::Build::new()
        .cpp(true)
        .std("gnu++14")
        .file("shim/head.cpp")
        .opt_level(3)
        .flag("-march=armv8.2-a+fp16")
        .compile("fbt_head");
}

/// Compiles the part that runs on the GPU.
fn crop() -> PathBuf {
    let out = Path::new(&env::var("OUT_DIR").unwrap()).join("crop.o");
    let ok = Command::new("/usr/local/cuda/bin/nvcc")
        .args([
            "-c",
            "shim/crop.cu",
            "-O3",
            "-std=c++14",
            "-Xcompiler",
            "-fPIC",
        ])
        .args(["-gencode", "arch=compute_72,code=sm_72", "-o"])
        .arg(&out)
        .status()
        .expect("nvcc");
    assert!(ok.success(), "nvcc failed");
    out
}
