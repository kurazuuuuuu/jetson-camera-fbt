fn main() {
    println!("cargo:rerun-if-changed=shim");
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

/// Compiles the part that runs on the GPU.
fn crop() -> std::path::PathBuf {
    let out = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("crop.o");
    let ok = std::process::Command::new("/usr/local/cuda/bin/nvcc")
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
