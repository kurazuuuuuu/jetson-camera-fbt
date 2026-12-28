use std::env;

fn main() {
    println!("cargo:rerun-if-changed=shim");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    assert_eq!(arch, "aarch64", "fbt supports arm64 only");

    let mut cpp = cc::Build::new();
    cpp.cpp(true).std("c++14").file("shim/jpeg.cpp");
    if env::var_os("CARGO_FEATURE_TENSORRT").is_some() {
        cpp.file("shim/trt.cpp")
            .include("third_party/nvinfer/usr/include/aarch64-linux-gnu")
            .include("/usr/local/cuda/include")
            .flag("-Wno-deprecated-declarations");
    } else {
        cpp.file("shim/trt_none.cpp");
    }
    cpp.compile("fbt_trt");
    cc::Build::new()
        .cpp(true)
        .std("gnu++14")
        .file("shim/head.cpp")
        .opt_level(3)
        .flag("-march=armv8.2-a+fp16")
        .compile("fbt_head");
    println!("cargo:rustc-link-lib=dylib=jpeg");

    if env::var_os("CARGO_FEATURE_TENSORRT").is_some() {
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=dylib=cudart");
        // The -dev symlink is not installed system-wide, so link the runtime soname.
        println!("cargo:rustc-link-arg=-l:libnvinfer.so.8");
        println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/local/cuda/lib64");
    }
}
