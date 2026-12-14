// Embeds the V-tech Software icon and version details into the Windows .exe,
// so Explorer, the desktop shortcut and a pinned taskbar button show the logo.
//
// (c) 2026 V-tech Software LLC. Licensed under the MIT License.
fn main() {
    println!("cargo:rerun-if-changed=assets/app.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/app.ico")
            .set("ProductName", "V-tech Crypto Forecaster")
            .set("FileDescription", "V-tech Crypto Forecaster")
            .set("CompanyName", "V-tech Software LLC")
            .set("LegalCopyright", "© 2026 V-tech Software LLC. Licensed under the MIT License.");
        if let Err(e) = res.compile() {
            panic!("Could not embed the icon into the .exe: {e}");
        }
    }
}
