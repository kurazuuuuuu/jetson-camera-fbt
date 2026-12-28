use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=shim");
    name_program();
    // Naming the program needs this script after every change in src/, but compiling the rest takes
    // half a minute.
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let (stamp, now) = (out.join("shim.stamp"), sum("cat build.rs shim/*"));
    if std::fs::read_to_string(&stamp).is_ok_and(|s| s == now) {
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-lib=static=fbt_trt");
        println!("cargo:rustc-link-lib=static=fbt_head");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    } else {
        compile();
        std::fs::write(&stamp, now).unwrap();
    }
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu/tegra");
    println!("cargo:rustc-link-lib=dylib=nvbufsurface");
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=jpeg");
    // The -dev symlink is not installed system-wide, so link the runtime soname.
    println!("cargo:rustc-link-arg=-l:libnvinfer.so.8");
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/local/cuda/lib64");
}

/// Tells the program its own commit and the hash of `src/`, which recordings mention.
fn name_program() {
    println!("cargo:rerun-if-changed=src");
    // Changes with every commit.
    if Path::new(".git/logs/HEAD").exists() {
        println!("cargo:rerun-if-changed=.git/logs/HEAD");
    }
    let commit = shell("git rev-parse --short=12 HEAD 2>/dev/null || echo unknown");
    println!("cargo:rustc-env=FBT_COMMIT={commit}");
    println!("cargo:rustc-env=FBT_SOURCE={}", sum("cat src/*.rs"));
}

fn sum(cat: &str) -> String {
    shell(&format!("export LC_ALL=C; {cat} | sha256sum | cut -c1-16"))
}

fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output();
    let out = out.expect("sh").stdout;
    String::from_utf8(out).expect("text").trim().into()
}

fn compile() {
    cc::Build::new()
        .cpp(true)
        .std("c++14")
        .file("shim/trt.cpp")
        .file("shim/jpeg.cpp")
        .file("shim/nvjpg.cpp")
        .object(crop())
        .include("/usr/src/jetson_multimedia_api/include")
        .include("third_party/nvinfer/usr/include/aarch64-linux-gnu")
        .include("/usr/local/cuda/include")
        .flag("-Wno-deprecated-declarations")
        .compile("fbt_trt");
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
    let out = Path::new(&std::env::var("OUT_DIR").unwrap()).join("crop.o");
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
