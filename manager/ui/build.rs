fn main() {
    // `fluent-dark` forces the dark variant of the standard widgets (ComboBox, ScrollView).
    let mut config = slint_build::CompilerConfiguration::new().with_style("fluent-dark".into());
    // Debug info in the generated Slint code is needed by the headless UI test harness
    // (ElementHandle lookup). Release builds stay lean unless explicitly requested.
    let debug_profile = std::env::var("PROFILE").map(|p| p == "debug").unwrap_or(true);
    if debug_profile || std::env::var_os("SLINT_EMIT_DEBUG_INFO").is_some() {
        config = config.with_debug_info(true);
    }
    slint_build::compile_with_config("ui/main.slint", config).expect("failed to compile Slint UI");
    println!("cargo:rerun-if-changed=ui");
    println!("cargo:rerun-if-env-changed=SLINT_EMIT_DEBUG_INFO");
}
