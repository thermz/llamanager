//! llamanager desktop application (Slint UI on top of `llamanager-core`).

slint::include_modules!();

mod controller;
mod draft;
mod view;
#[cfg(test)]
mod ui_tests;

fn main() {
    let ui = match AppWindow::new() {
        Ok(ui) => ui,
        Err(e) => {
            eprintln!("llamanager: cannot create the window: {e}");
            std::process::exit(1);
        }
    };
    let _controller = match controller::Controller::start(ui) {
        Ok(controller) => controller,
        Err(e) => {
            eprintln!("llamanager: startup failed: {e}");
            std::process::exit(1);
        }
    };
    if let Err(e) = _controller.borrow().show() {
        eprintln!("llamanager: cannot show the window: {e}");
        std::process::exit(1);
    }
    if let Err(e) = slint::run_event_loop() {
        eprintln!("llamanager: event loop error: {e}");
        std::process::exit(1);
    }
}
