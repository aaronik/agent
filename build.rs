fn main() {
    let source = "src/tools/computer_macos.m";
    println!("cargo:rerun-if-changed={source}");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    cc::Build::new()
        .file(source)
        .flag("-fobjc-arc")
        .flag("-fblocks")
        .flag("-Werror")
        .compile("agent_computer_macos");
    for framework in [
        "AppKit",
        "ApplicationServices",
        "ImageIO",
        "CoreText",
        "ScreenCaptureKit",
    ] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}
