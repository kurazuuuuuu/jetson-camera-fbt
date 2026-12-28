use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shim");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    assert_eq!(arch, "aarch64", "fbt supports arm64 only");

    let jetson = env::var_os("CARGO_FEATURE_JETSON").is_some();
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
