//! Headless end-to-end UI tests.
//!
//! They drive the real Slint UI through the testing backend (software renderer), verify the
//! resulting state and JSON files, and save PNG screenshots of key screens for visual review.

use std::cell::RefCell;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard};

use i_slint_backend_testing as testing;
use i_slint_backend_testing::AccessibleRole;
use slint::platform::WindowEvent;
use slint::private_unstable_api::re_exports::{PointerEventButton, WindowInner};
use slint::{ComponentHandle, Model};

use crate::controller::Controller;
use crate::{App, AppWindow};
use llamanager_core::adapter::llama_cpp::ADAPTER_ID;
use llamanager_core::adapter::{Adapter, LlamaCppAdapter};

static ENV_LOCK: Mutex<()> = Mutex::new(());
const SHOTS_DIR: &str = "/tmp/llamanager-shots";

fn init_headless() {
    let platform = testing::TestingBackend::new(testing::TestingBackendOptions {
        mock_time: true,
        threading: false,
        renderer_name: Some("software".into()),
    });
    let _ = slint::platform::set_platform(Box::new(platform));
}

struct EnvGuard {
    key: &'static str,
    old: Option<std::ffi::OsString>,
}

impl EnvGuard {
    fn set(key: &'static str, value: impl AsRef<OsStr>) -> Self {
        let old = std::env::var_os(key);
        // SAFETY: all tests mutating env vars serialize through ENV_LOCK and the variables are
        // only read synchronously inside Controller::start.
        unsafe { std::env::set_var(key, value) };
        Self { key, old }
    }

    fn unset(key: &'static str) -> Self {
        let old = std::env::var_os(key);
        unsafe { std::env::remove_var(key) };
        Self { key, old }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        unsafe {
            match &self.old {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

/// Creates a fake lab folder with a llama-server executable and two GGUF files.
fn setup_lab(root: &Path) {
    let bin = root.join("llama.cpp/bin");
    fs::create_dir_all(&bin).unwrap();
    let exe = bin.join(LlamaCppAdapter::executable_file_name());
    fs::write(&exe, "#!/bin/sh\nexit 0\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
    }
    fs::create_dir_all(root.join("models/other")).unwrap();
    fs::write(root.join("models/qwen.gguf"), vec![7u8; 2048]).unwrap();
    fs::write(root.join("models/other/ling.gguf"), vec![3u8; 1024]).unwrap();
}

struct Harness {
    ctl: Rc<RefCell<Controller>>,
    ui: Rc<AppWindow>,
    _lock: MutexGuard<'static, ()>,
}

impl Harness {
    fn start(config_dir: &Path, proposal: Option<&Path>) -> Harness {
        let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        init_headless();
        let ui = AppWindow::new().unwrap();
        let ctl = {
            let _c = EnvGuard::set("LLAMANAGER_CONFIG_DIR", config_dir);
            let _w = match proposal {
                Some(p) => EnvGuard::set("LLAMANAGER_WORKSPACE", p),
                None => EnvGuard::unset("LLAMANAGER_WORKSPACE"),
            };
            Controller::start(ui).unwrap()
        };
        let ui = Rc::new(ctl.borrow().ui_weak().upgrade().unwrap());
        ctl.borrow().show().unwrap();
        Harness { ctl, ui, _lock: lock }
    }

    fn app(&self) -> App<'_> {
        self.ui.global::<App>()
    }
}

fn find_optional(ui: &AppWindow, label: &str) -> Option<testing::ElementHandle> {
    testing::ElementQuery::from_root(ui)
        .match_accessible_label(label)
        .find_first()
}

fn find_role(ui: &AppWindow, role: testing::AccessibleRole, label: &str) -> Option<testing::ElementHandle> {
    testing::ElementQuery::from_root(ui)
        .match_accessible_role(role)
        .match_accessible_label(label)
        .find_first()
}

fn find_all_role(ui: &AppWindow, role: testing::AccessibleRole, label: &str) -> Vec<testing::ElementHandle> {
    testing::ElementQuery::from_root(ui)
        .match_accessible_role(role)
        .match_accessible_label(label)
        .find_all()
}

fn find_all(ui: &AppWindow, label: &str) -> Vec<testing::ElementHandle> {
    testing::ElementQuery::from_root(ui)
        .match_accessible_label(label)
        .find_all()
}

fn save_png(ui: &AppWindow, name: &str) {
    save_window_png(ui, name);
}

/// Saves a screenshot of any Slint window component (main window or the chat window).
fn save_window_png<T: ComponentHandle>(ui: &T, name: &str) {
    let _ = fs::create_dir_all(SHOTS_DIR);
    let path = PathBuf::from(SHOTS_DIR).join(name);
    let snapshot = ui.window().take_snapshot().expect("software renderer snapshot");
    let file = fs::File::create(&path).expect("create screenshot file");
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), snapshot.width(), snapshot.height());
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    let bytes: Vec<u8> = snapshot.as_slice().iter().flat_map(|p| [p.r, p.g, p.b, p.a]).collect();
    writer.write_image_data(&bytes).unwrap();
}

fn scroll_view(ui: &AppWindow, view_id: &str, delta_y: f32) -> bool {
    let needle = view_id.to_string();
    let Some(view) = testing::ElementQuery::from_root(ui)
        .match_predicate(move |e| e.id().is_some_and(|id| id.contains(&needle)))
        .find_first()
    else {
        return false;
    };
    view.scroll(0.0, delta_y);
    testing::mock_elapsed_time(std::time::Duration::from_millis(80));
    true
}

/// Scrolls the scroll view with id `view_id` until `pred` finds the wanted element in the
/// accessibility tree (which only exposes elements inside the visible viewport).
fn reveal_in(ui: &AppWindow, view_id: &str, pred: impl Fn() -> bool) -> bool {
    if pred() {
        return true;
    }
    for dir in [-180.0f32, 180.0] {
        for _ in 0..40 {
            if pred() {
                return true;
            }
            if !scroll_view(ui, view_id, dir) {
                return pred();
            }
        }
    }
    pred()
}

fn reveal_any_scroll(ui: &AppWindow, pred: impl Fn() -> bool) -> bool {
    if pred() {
        return true;
    }
    for view in ["settings-scroll", "body-scroll", "profiles-scroll", "issues-scroll"] {
        if reveal_in(ui, view, &pred) {
            return true;
        }
    }
    pred()
}

/// Scrolls the enclosing scroll view so that the element found by `finder` sits comfortably
/// inside the visible area (clicks at clipped edges would miss the element).
fn bring_into_view(
    ui: &AppWindow,
    finder: &dyn Fn() -> Option<testing::ElementHandle>,
) -> Option<testing::ElementHandle> {
    for attempt in 0..24 {
        let handle = finder()?;
        let pos = handle.absolute_position();
        let size = handle.size();
        let center_y = pos.y + size.height / 2.0;
        if (150.0..=715.0).contains(&center_y) || attempt == 23 {
            return Some(handle);
        }
        // Negative delta scrolls the content down (element moves up) and vice versa.
        let dy = if center_y > 715.0 { -140.0 } else { 140.0 };
        let snapshot = |f: &dyn Fn() -> Option<testing::ElementHandle>| {
            f().map(|h| (h.absolute_position().x, h.absolute_position().y))
        };
        let before = snapshot(finder);
        let mut moved = false;
        for view in ["body-scroll", "settings-scroll", "profiles-scroll", "issues-scroll"] {
            if !scroll_view(ui, view, dy) {
                continue;
            }
            if snapshot(finder) != before {
                moved = true;
                break;
            }
        }
        if !moved {
            return finder();
        }
    }
    finder()
}

fn clickable_finder<'a>(ui: &'a AppWindow, label: &'a str) -> impl Fn() -> Option<testing::ElementHandle> + 'a {
    move || {
        find_role(ui, AccessibleRole::Button, label)
            .or_else(|| find_role(ui, AccessibleRole::Checkbox, label))
            .or_else(|| find_role(ui, AccessibleRole::Combobox, label))
            .or_else(|| find_optional(ui, label))
    }
}

/// Clicks a button (or any element with a TouchArea) by its accessible label, scrolling the
/// settings panel or editor when the element is outside the current viewport.
fn is_fixed_chrome(label: &str) -> bool {
    matches!(
        label,
        "Save Profile" | "Revert" | "Duplicate" | "Delete" | "New Profile" | "Close" | "Start" | "Stop" | "Restart"
    )
}

fn click(ui: &AppWindow, label: &str) {
    let finder = clickable_finder(ui, label);
    if finder().is_none() {
        let _ = reveal_any_scroll(ui, || finder().is_some());
    }
    let handle = if is_fixed_chrome(label) {
        finder().or_else(|| find_optional(ui, label))
    } else {
        bring_into_view(ui, &finder)
    }
        .or_else(|| find_optional(ui, label))
        .unwrap_or_else(|| panic!("no clickable element with accessible label {label:?}"));
    handle.mock_single_click(PointerEventButton::Left);
}

fn click_nth(ui: &AppWindow, label: &str, n: usize) {
    let collect = || {
        let handles = find_all_role(ui, AccessibleRole::Button, label);
        if handles.is_empty() { find_all(ui, label) } else { handles }
    };
    if collect().len() <= n {
        let _ = reveal_any_scroll(ui, || collect().len() > n);
    }
    let nth = || collect().into_iter().nth(n);
    if let Some(handle) = bring_into_view(ui, &nth) {
        handle.mock_single_click(PointerEventButton::Left);
        return;
    }
    let handles = collect();
    assert!(
        n < handles.len(),
        "expected at least {} elements labelled {label:?}, found {}",
        n + 1,
        handles.len()
    );
    handles[n].mock_single_click(PointerEventButton::Left);
}

/// Simulates the user entering text in a TextField (through its accessible value action),
/// scrolling the editor or settings panel when needed.
fn type_into(ui: &AppWindow, label: &str, text: &str) {
    let finder = || find_role(ui, AccessibleRole::TextInput, label);
    if finder().is_none() {
        let _ = reveal_any_scroll(ui, || finder().is_some());
    }
    let handle = finder().unwrap_or_else(|| {
        let labels: Vec<String> = testing::ElementQuery::from_root(ui)
            .match_accessible_role(AccessibleRole::TextInput)
            .find_all()
            .into_iter()
            .filter_map(|h| h.accessible_label().map(|l| l.to_string()))
            .collect();
        panic!("no text input with accessible label {label:?}; visible: {labels:?}");
    });
    handle.set_accessible_value(text);
}

#[test]
fn ui_full_configuration_flow() {
    let tmp = tempfile::tempdir().unwrap();
    let lab = tmp.path().join("lab");
    setup_lab(&lab);
    let config_dir = tmp.path().join("config");
    let lab_str = lab.to_string_lossy().into_owned();
    let exe = lab.join("llama.cpp/bin").join(LlamaCppAdapter::executable_file_name());
    let qwen_model = lab.join("models/qwen.gguf");

    let h = Harness::start(&config_dir, Some(&lab));
    let ui = Rc::clone(&h.ui);
    save_png(&ui, "01_chooser.png");

    // ---------- First launch: workspace chooser ----------
    {
        let app = h.app();
        assert!(app.get_show_chooser());
        assert_eq!(app.get_chooser_path(), lab_str);
        assert_eq!(app.get_chooser_error(), "");
    }
    // A non-existent folder is rejected with a friendly message.
    type_into(&ui, "Workspace path", &tmp.path().join("does-not-exist").to_string_lossy());
    click(&ui, "Use This Workspace");
    assert!(h.app().get_show_chooser());
    assert!(h.app().get_chooser_error().contains("does not exist"), "{}", h.app().get_chooser_error());
    // A file is rejected too.
    let file = tmp.path().join("plain.txt");
    fs::write(&file, "x").unwrap();
    type_into(&ui, "Workspace path", &file.to_string_lossy());
    click(&ui, "Use This Workspace");
    assert!(h.app().get_chooser_error().contains("not a folder"), "{}", h.app().get_chooser_error());
    save_png(&ui, "02_chooser_error.png");

    // Valid folder: layout is created, choice persisted, main view shown.
    type_into(&ui, "Workspace path", &lab_str);
    click(&ui, "Use This Workspace");
    {
        let app = h.app();
        assert!(!app.get_show_chooser(), "chooser error: {}", app.get_chooser_error());
        assert_eq!(app.get_workspace_path(), lab_str);
        assert_eq!(app.get_watcher_state(), "on");
        assert_eq!(app.get_watcher_note(), "Watcher on");
        assert!(app.get_watcher_active());
        assert_eq!(app.get_profiles().row_count(), 0);
        assert_eq!(app.get_issues().row_count(), 0);
        assert!(!app.get_editor_open());
        assert_eq!(app.get_error_save(), "");
    }
    assert!(lab.join("backends").is_dir());
    assert!(lab.join("profiles").is_dir());
    assert!(lab.join("system-prompts").is_dir());
    let bootstrap_text = fs::read_to_string(config_dir.join("bootstrap.json")).expect("bootstrap.json saved");
    let bootstrap: serde_json::Value = serde_json::from_str(&bootstrap_text).unwrap();
    assert_eq!(bootstrap["schema_version"], 1);
    assert_eq!(bootstrap["workspace"], lab_str);
    let settings: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(lab.join("settings.json")).unwrap()).unwrap();
    assert_eq!(settings["schema_version"], 1);
    assert_eq!(settings["watcher_enabled"], true);
    assert_eq!(settings["model_directories"], serde_json::json!([lab.join("models")]));

    // ---------- Local Backend CRUD via Settings ----------
    click(&ui, "Settings");
    assert!(h.app().get_settings_open());
    save_png(&ui, "03_settings_empty.png");
    click(&ui, "Add Local Backend");
    assert!(h.app().get_backend_editor_open());
    assert!(h.app().get_backend_editor_is_new());
    {
        let labels = h.app().get_adapter_labels();
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            assert_eq!(labels.row_count(), 3);
            assert_eq!(labels.row_data(2).unwrap(), "MLX-VLM (v0.8.6)");
        } else {
            assert_eq!(labels.row_count(), 2);
        }
        assert_eq!(labels.row_data(0).unwrap(), "llama.cpp (v1.1.1-dev)");
        assert_eq!(labels.row_data(1).unwrap(), "Fermion (v0.3.45)");
    }

    // Directory without llama-server -> live check fails and saving is refused.
    type_into(&ui, "Backend name", "Lab llama.cpp");
    type_into(&ui, "Backend directory", &lab.join("models").to_string_lossy());
    assert!(!h.app().get_backend_check_ok());
    assert!(h.app().get_backend_check().contains("not found"), "{}", h.app().get_backend_check());
    click(&ui, "Create Local Backend");
    assert!(h.app().get_backend_editor_open(), "dialog must stay open on validation error");
    assert!(h.app().get_backend_editor_error().contains("not found"), "{}", h.app().get_backend_editor_error());
    assert!(!lab.join("backends/lab-llama-cpp.json").exists());
    save_png(&ui, "04_backend_editor_error.png");

    // Correct directory -> executable found, save succeeds.
    type_into(&ui, "Backend directory", &lab.join("llama.cpp/bin").to_string_lossy());
    assert!(h.app().get_backend_check_ok(), "{}", h.app().get_backend_check());
    assert!(h.app().get_backend_check().contains("llama-server"));
    click(&ui, "Create Local Backend");
    assert!(!h.app().get_backend_editor_open(), "error: {}", h.app().get_backend_editor_error());
    {
        let app = h.app();
        assert_eq!(app.get_backends().row_count(), 1);
        let row = app.get_backends().row_data(0).unwrap();
        assert_eq!(row.id, "lab-llama-cpp");
        assert_eq!(row.name, "Lab llama.cpp");
        assert_eq!(row.adapter, "llama.cpp (v1.1.1-dev)");
        assert!(row.ok);
        assert_eq!(row.directory, lab.join("llama.cpp/bin").to_string_lossy().as_ref());
    }
    let saved_backend: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(lab.join("backends/lab-llama-cpp.json")).unwrap()).unwrap();
    assert_eq!(saved_backend["schema_version"], 1);
    assert_eq!(saved_backend["id"], "lab-llama-cpp");
    assert_eq!(saved_backend["name"], "Lab llama.cpp");
    assert_eq!(saved_backend["adapter"], ADAPTER_ID);
    assert_eq!(saved_backend["directory"], lab.join("llama.cpp/bin").to_string_lossy().as_ref());

    // Toggle the watcher off and on again (persisted to settings.json).
    click(&ui, "Enable filesystem watcher");
    assert!(!h.app().get_settings_watcher_enabled());
    assert_eq!(h.app().get_watcher_state(), "off");
    let settings_off: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(lab.join("settings.json")).unwrap()).unwrap();
    assert_eq!(settings_off["watcher_enabled"], false);
    click(&ui, "Enable filesystem watcher");
    assert!(h.app().get_settings_watcher_enabled());
    assert_eq!(h.app().get_watcher_state(), "on");

    // Edit the backend: the id (and file name) stays stable, the display name changes.
    click(&ui, "Edit");
    assert!(h.app().get_backend_editor_open());
    assert!(!h.app().get_backend_editor_is_new());
    assert_eq!(h.app().get_backend_name(), "Lab llama.cpp");
    assert!(h.app().get_backend_check_ok());
    type_into(&ui, "Backend name", "Lab llama.cpp (edited)");
    click(&ui, "Save Changes");
    assert!(!h.app().get_backend_editor_open(), "error: {}", h.app().get_backend_editor_error());
    {
        let row = h.app().get_backends().row_data(0).unwrap();
        assert_eq!(row.id, "lab-llama-cpp");
        assert_eq!(row.name, "Lab llama.cpp (edited)");
    }
    let edited_backend: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(lab.join("backends/lab-llama-cpp.json")).unwrap()).unwrap();
    assert_eq!(edited_backend["id"], "lab-llama-cpp");
    assert_eq!(edited_backend["name"], "Lab llama.cpp (edited)");
    // Rename it back so later assertions read naturally.
    click(&ui, "Edit");
    type_into(&ui, "Backend name", "Lab llama.cpp");
    click(&ui, "Save Changes");
    assert!(!h.app().get_backend_editor_open());
    assert_eq!(h.app().get_backends().row_data(0).unwrap().name, "Lab llama.cpp");
    // An empty directory falls back to PATH. When llama-server is not on PATH and no direct
    // path is configured, this is a yellow non-blocking warning: saving is allowed.
    click(&ui, "Edit");
    type_into(&ui, "Backend directory", "");
    assert!(h.app().get_backend_check_warning(), "{}", h.app().get_backend_check());
    assert!(!h.app().get_backend_check_ok());
    assert!(h.app().get_backend_check().contains("not found on PATH"), "{}", h.app().get_backend_check());
    click(&ui, "Save Changes");
    assert!(!h.app().get_backend_editor_open(), "error: {}", h.app().get_backend_editor_error());
    {
        let row = h.app().get_backends().row_data(0).unwrap();
        assert_eq!(row.directory, "(PATH)");
        assert!(!row.ok);
        assert!(row.warning);
        assert!(row.warning_text.contains("not found on PATH"), "{}", row.warning_text);
        assert_eq!(row.status, "", "PATH fallback warning must not be a red error");
    }
    // Configuring a direct path removes the warning.
    click(&ui, "Edit");
    type_into(&ui, "Backend directory", &lab.join("llama.cpp/bin").to_string_lossy());
    assert!(h.app().get_backend_check_ok());
    assert!(!h.app().get_backend_check_warning());
    click(&ui, "Save Changes");
    assert!(!h.app().get_backend_editor_open(), "error: {}", h.app().get_backend_editor_error());
    {
        let row = h.app().get_backends().row_data(0).unwrap();
        assert_eq!(row.directory, lab.join("llama.cpp/bin").to_string_lossy().as_ref());
        assert!(row.ok);
        assert!(!row.warning);
    }

    // Delete the backend: confirmation dialog, then cancel keeps it.
    click(&ui, "Delete Local Backend");
    assert!(h.app().get_confirm_open());
    assert_eq!(h.app().get_confirm_label(), "Delete Backend");
    save_png(&ui, "05_confirm_delete_backend.png");
    click(&ui, "Cancel");
    assert!(!h.app().get_confirm_open());
    assert!(lab.join("backends/lab-llama-cpp.json").exists());
    save_png(&ui, "06_settings_with_backend.png");
    click(&ui, "Close");
    assert!(!h.app().get_settings_open());

    // ---------- Create a profile ----------
    click(&ui, "New Profile");
    {
        let app = h.app();
        assert!(app.get_editor_open());
        assert!(app.get_draft_is_new());
        assert!(!app.get_draft_dirty());
        assert_eq!(app.get_draft_host(), "127.0.0.1");
        assert_eq!(app.get_draft_port(), "8080");
        assert_eq!(app.get_backend_index(), 0);
        assert_eq!(app.get_options().row_count(), 18);
        assert_eq!(app.get_model_quick_labels().row_count(), 3); // placeholder + 2 gguf
        assert!(app.get_model_quick_enabled());
        assert!(app.get_model_quick_hint().contains("2 .gguf model(s) found"));
        // Nothing can be previewed yet.
        assert_eq!(app.get_command_preview(), "");
        assert_eq!(app.get_command_preview_error(), "");
        assert!(!app.get_preview_copy_enabled());
    }

    // Real keyboard typing: clicking the Name field focuses the inner TextInput and typed
    // characters reach the draft through the regular edited() path.
    {
        let name_input = find_role(&ui, AccessibleRole::TextInput, "Name").expect("name input");
        name_input.mock_single_click(PointerEventButton::Left);
        testing::mock_elapsed_time(std::time::Duration::from_millis(30));
        let adapter = WindowInner::from_pub(ui.window()).window_adapter();
        for ch in "qwen".chars() {
            let text = slint::SharedString::from(ch.to_string());
            adapter.window().dispatch_event(WindowEvent::KeyPressed { text: text.clone() });
            adapter.window().dispatch_event(WindowEvent::KeyReleased { text });
        }
        testing::mock_elapsed_time(std::time::Duration::from_millis(30));
        assert_eq!(h.app().get_draft_name(), "qwen");
        assert!(h.app().get_draft_dirty());
        assert_eq!(name_input.accessible_value().as_deref(), Some("qwen"));
    }

    // Picking from the quick list fills the model path and resets the picker.
    h.ctl.borrow_mut().quick_model_selected_for_test(1);
    assert_eq!(h.app().get_draft_model(), lab.join("models/other/ling.gguf").to_string_lossy().as_ref());
    assert_eq!(h.app().get_model_quick_index(), 0);
    assert!(h.app().get_command_preview().contains("ling.gguf"), "{}", h.app().get_command_preview());
    // Picking the placeholder index (0) changes nothing.
    h.ctl.borrow_mut().quick_model_selected_for_test(0);
    assert_eq!(h.app().get_draft_model(), lab.join("models/other/ling.gguf").to_string_lossy().as_ref());
    type_into(&ui, "Model path", &qwen_model.to_string_lossy());
    assert!(h.app().get_error_model().is_empty());

    // Keyboard typing in a schema-driven option field updates the row model and the preview on
    // every keystroke, without losing focus or cursor position.
    {
        let alias = bring_into_view(&ui, &|| find_role(&ui, AccessibleRole::TextInput, "Option alias"))
            .expect("alias option field");
        alias.mock_single_click(PointerEventButton::Left);
        testing::mock_elapsed_time(std::time::Duration::from_millis(30));
        let adapter = WindowInner::from_pub(ui.window()).window_adapter();
        for ch in "abc".chars() {
            let text = slint::SharedString::from(ch.to_string());
            adapter.window().dispatch_event(WindowEvent::KeyPressed { text: text.clone() });
            adapter.window().dispatch_event(WindowEvent::KeyReleased { text });
            testing::mock_elapsed_time(std::time::Duration::from_millis(10));
        }
        assert_eq!(h.app().get_draft_name(), "qwen"); // name draft untouched
        assert!(h.app().get_command_preview().contains("--alias abc"), "{}", h.app().get_command_preview());
        let alias_row = h.app().get_options().row_data(0).unwrap();
        assert_eq!(alias_row.key, "alias");
        assert_eq!(alias_row.value_text, "abc");
        assert!(alias_row.is_set);
        // Clear it again so the rest of the flow starts from a clean option.
        type_into(&ui, "Option alias", "");
        assert!(!h.app().get_command_preview().contains("--alias"));
    }

    // Invalid port -> live validation message, no preview, save blocked.
    type_into(&ui, "Port", "not-a-port");
    assert!(h.app().get_command_preview_error().contains("valid port"), "{}", h.app().get_command_preview_error());
    click(&ui, "Save Profile");
    assert!(h.app().get_draft_is_new());
    assert_eq!(h.app().get_error_port(), "Port must be a number between 1 and 65535.");
    assert!(!lab.join("profiles").read_dir().unwrap().any(|e| e.unwrap().path().extension().is_some()));
    save_png(&ui, "07_editor_errors.png");

    // Fill the form.
    type_into(&ui, "Name", "Qwen3.5 4B Coder");
    type_into(&ui, "Port", "8080");
    assert_eq!(h.app().get_error_port(), "");
    type_into(&ui, "Option alias", "qwen-coder");
    type_into(&ui, "Option ctx_size", "65536");
    type_into(&ui, "Option n_gpu_layers", "99");
    type_into(&ui, "Option temperature", "1.0");
    // Enum chip: flash_attn = on (JSON will contain "on").
    click(&ui, "Enum flash_attn = on");
    // Bool toggles: jinja default true -> off ( --no-jinja ), mlock default false -> on, metrics -> on.
    click(&ui, "Option jinja");
    click(&ui, "Option mlock");
    click(&ui, "Option metrics");
    // Invalid option value is reported live and blocks the preview and saving.
    type_into(&ui, "Option top_k", "many");
    assert!(h.app().get_command_preview_error().contains("invalid option values"), "{}", h.app().get_command_preview_error());
    assert!(h.app().get_command_preview().is_empty());
    type_into(&ui, "Option top_k", "");
    assert_eq!(h.app().get_command_preview_error(), "");

    // Extra arguments: add three, edit them, reorder with the move buttons.
    click(&ui, "Add argument");
    click(&ui, "Add argument");
    click(&ui, "Add argument");
    type_into(&ui, "Extra argument 1", "--verbose");
    type_into(&ui, "Extra argument 2", "q8_0");
    type_into(&ui, "Extra argument 3", "--cache-type-k");
    click_nth(&ui, "Move argument up", 2); // swap #2 and #3 -> --verbose, --cache-type-k, q8_0
    type_into(&ui, "Extra argument 1", "--verbose");
    {
        let args = h.app().get_extra_args();
        assert_eq!(args.row_count(), 3);
        assert_eq!(args.row_data(0).unwrap().value, "--verbose");
        assert_eq!(args.row_data(1).unwrap().value, "--cache-type-k");
        assert_eq!(args.row_data(2).unwrap().value, "q8_0");
        assert_eq!(args.row_data(2).unwrap().index, 2);
    }
    // An empty extra argument blocks the preview.
    click(&ui, "Add argument");
    assert!(h.app().get_command_preview_error().contains("empty extra argument"), "{}", h.app().get_command_preview_error());
    click_nth(&ui, "Remove argument", 3);
    assert_eq!(h.app().get_extra_args().row_count(), 3);

    // Live command preview.
    let expected_preview = format!(
        "{} -m {} --host 127.0.0.1 --port 8080 --alias qwen-coder -c 65536 -ngl 99 -fa on --no-jinja -lm mlock --metrics --temp 1.0 --verbose --cache-type-k q8_0",
        exe.display(),
        qwen_model.display()
    );
    {
        let app = h.app();
        assert_eq!(app.get_command_preview_error(), "");
        assert_eq!(app.get_command_preview(), expected_preview.as_str());
        assert!(app.get_preview_copy_enabled());
        assert!(app.get_draft_dirty());
        assert!(app.get_model_note().is_empty());
    }
    save_png(&ui, "08_editor_filled_top.png");

    // Save.
    click(&ui, "Save Profile");
    {
        let app = h.app();
        assert!(!app.get_draft_is_new(), "save error: {}", app.get_error_save());
        assert_eq!(app.get_draft_id(), "qwen3-5-4b-coder");
        assert!(!app.get_draft_dirty());
        assert_eq!(app.get_selected_id(), "qwen3-5-4b-coder");
        assert_eq!(app.get_profiles().row_count(), 1);
        let row = app.get_profiles().row_data(0).unwrap();
        assert_eq!(row.id, "qwen3-5-4b-coder");
        assert_eq!(row.name, "Qwen3.5 4B Coder");
        assert_eq!(row.subtitle, "Lab llama.cpp · 127.0.0.1:8080");
        assert_eq!(row.status, "stopped");
        assert!(!row.warning);
    }
    let profile_path = lab.join("profiles/qwen3-5-4b-coder.json");
    let saved_profile: serde_json::Value = serde_json::from_str(&fs::read_to_string(&profile_path).unwrap()).unwrap();
    assert_eq!(
        saved_profile,
        serde_json::json!({
            "schema_version": 1,
            "id": "qwen3-5-4b-coder",
            "name": "Qwen3.5 4B Coder",
            "backend": "lab-llama-cpp",
            "model": qwen_model.to_string_lossy(),
            "host": "127.0.0.1",
            "port": 8080,
            "options": {
                "alias": "qwen-coder",
                "ctx_size": 65536,
                "n_gpu_layers": 99,
                "flash_attn": "on",
                "jinja": false,
                "mlock": true,
                "metrics": true,
                "temperature": 1.0
            },
            "extra_args": ["--verbose", "--cache-type-k", "q8_0"]
        }),
        "actual saved file: {saved_profile}"
    );
    // Remove the top_k value we typed above? (it was cleared) -> ensure it is absent.
    assert!(saved_profile["options"].get("top_k").is_none());

    // ---------- Edit the saved profile ----------
    type_into(&ui, "Port", "8085");
    type_into(&ui, "Option ctx_size", "8192");
    assert!(h.app().get_draft_dirty());
    assert!(h.app().get_command_preview().contains("--port 8085"));
    assert!(h.app().get_command_preview().contains("-c 8192"));
    // Invalid option blocks saving; the file on disk is untouched.
    type_into(&ui, "Option ctx_size", "12x");
    click(&ui, "Save Profile");
    assert!(h.app().get_draft_dirty());
    let on_disk: serde_json::Value = serde_json::from_str(&fs::read_to_string(&profile_path).unwrap()).unwrap();
    assert_eq!(on_disk["port"], 8080);
    assert_eq!(on_disk["options"]["ctx_size"], 65536);

    // Revert restores the saved values.
    click(&ui, "Revert");
    {
        let app = h.app();
        assert!(!app.get_draft_dirty());
        assert_eq!(app.get_draft_port(), "8080");
        assert_eq!(app.get_command_preview(), expected_preview.as_str());
    }

    // Reset the ctx_size option to default with its reset button, then set a new value.
    click(&ui, "Reset ctx_size to default");
    assert!(h.app().get_draft_dirty());
    assert!(!h.app().get_command_preview().contains(" -c "));
    type_into(&ui, "Option ctx_size", "8192");
    type_into(&ui, "Port", "8085");
    click(&ui, "Save Profile");
    assert!(!h.app().get_draft_dirty(), "save error: {}", h.app().get_error_save());
    let on_disk: serde_json::Value = serde_json::from_str(&fs::read_to_string(&profile_path).unwrap()).unwrap();
    assert_eq!(on_disk["port"], 8085);
    assert_eq!(on_disk["options"]["ctx_size"], 8192);
    assert_eq!(h.app().get_profiles().row_data(0).unwrap().subtitle, "Lab llama.cpp · 127.0.0.1:8085");
    save_png(&ui, "09_editor_saved.png");

    // ---------- Duplicate & delete ----------
    click(&ui, "Duplicate");
    {
        let app = h.app();
        assert!(app.get_draft_is_new());
        assert!(app.get_draft_dirty());
        assert_eq!(app.get_draft_name(), "Qwen3.5 4B Coder copy");
        assert_eq!(app.get_selected_id(), "");
    }
    click(&ui, "Save Profile");
    assert_eq!(h.app().get_draft_id(), "qwen3-5-4b-coder-copy");
    assert_eq!(h.app().get_profiles().row_count(), 2);
    assert!(lab.join("profiles/qwen3-5-4b-coder-copy.json").exists());

    // Select the original profile from the list; switching from a clean draft needs no confirm.
    click_nth(&ui, "Qwen3.5 4B Coder", 0);
    assert_eq!(h.app().get_draft_id(), "qwen3-5-4b-coder");

    // Dirty draft + click another profile -> confirmation dialog.
    type_into(&ui, "Name", "Qwen Renamed");
    click_nth(&ui, "Qwen3.5 4B Coder copy", 0);
    assert!(h.app().get_confirm_open());
    assert_eq!(h.app().get_confirm_title(), "Discard unsaved changes?");
    click(&ui, "Cancel");
    assert_eq!(h.app().get_draft_id(), "qwen3-5-4b-coder");
    assert_eq!(h.app().get_draft_name(), "Qwen Renamed");
    click_nth(&ui, "Qwen3.5 4B Coder copy", 0);
    click(&ui, "Discard Changes");
    assert_eq!(h.app().get_draft_id(), "qwen3-5-4b-coder-copy");
    assert!(!h.app().get_draft_dirty());

    // Delete the copy (confirmation -> file removed -> editor closed).
    click(&ui, "Delete");
    assert!(h.app().get_confirm_open());
    assert_eq!(h.app().get_confirm_label(), "Delete Profile");
    click(&ui, "Delete Profile");
    assert!(!lab.join("profiles/qwen3-5-4b-coder-copy.json").exists());
    assert_eq!(h.app().get_profiles().row_count(), 1);
    assert!(!h.app().get_editor_open());
    save_png(&ui, "10_main_after_delete.png");

    // ---------- Agent-written files, invalid files, Refresh ----------
    fs::write(
        lab.join("profiles/agent-model.json"),
        r#"{
          "schema_version": 1,
          "id": "agent-model",
          "name": "Agent Model",
          "backend": "lab-llama-cpp",
          "model": "models/other/ling.gguf",
          "host": "localhost",
          "port": 8090,
          "options": { "flash_attn": true, "ctx_size": 4096, "temperature": 1 },
          "extra_args": ["--jinja"]
        }"#,
    )
    .unwrap();
    fs::write(lab.join("profiles/broken.json"), "{ this is not json").unwrap();
    fs::write(
        lab.join("profiles/wrong-id.json"),
        r#"{"schema_version":1,"id":"other","name":"X","backend":"lab-llama-cpp","model":"models/qwen.gguf","port":8091}"#,
    )
    .unwrap();
    fs::write(
        lab.join("profiles/bad-option.json"),
        r#"{"schema_version":1,"id":"bad-option","name":"Bad Option","backend":"lab-llama-cpp","model":"models/qwen.gguf","port":8092,"options":{"ctx_size":"lots","unknown_key":1}}"#,
    )
    .unwrap();
    fs::write(lab.join("profiles/.hidden.json"), "{ ignored").unwrap();
    click(&ui, "Refresh");
    {
        let app = h.app();
        assert_eq!(app.get_profiles().row_count(), 2);
        let ids: Vec<String> = (0..app.get_profiles().row_count())
            .map(|i| app.get_profiles().row_data(i).unwrap().id.to_string())
            .collect();
        assert!(ids.contains(&"agent-model".to_string()) && ids.contains(&"qwen3-5-4b-coder".to_string()), "{ids:?}");
        assert_eq!(app.get_issues().row_count(), 3, "{:?}", (0..app.get_issues().row_count()).map(|i| app.get_issues().row_data(i).unwrap().text).collect::<Vec<_>>());
        let issues: Vec<String> = (0..app.get_issues().row_count()).map(|i| app.get_issues().row_data(i).unwrap().text.to_string()).collect();
        let joined = issues.join("\n");
        assert!(joined.contains("profiles/broken.json: invalid JSON"), "{joined}");
        assert!(joined.contains("id \"other\" does not match the file name \"wrong-id.json\""), "{joined}");
        assert!(joined.contains("options.unknown_key: unknown option"), "{joined}");
        assert!(joined.contains("options.ctx_size: must be an integer"), "{joined}");
        assert!(!joined.contains(".hidden.json"));
    }
    // Open the agent-written profile: JSON bool flash_attn -> "on" chip, options preserved.
    click(&ui, "Agent Model");
    {
        let app = h.app();
        assert_eq!(app.get_draft_id(), "agent-model");
        assert!(!app.get_draft_dirty());
        assert_eq!(app.get_draft_host(), "localhost");
        assert_eq!(app.get_draft_port(), "8090");
        let preview = app.get_command_preview().to_string();
        let expected = format!(
            "{} -m {} --host localhost --port 8090 -c 4096 -fa on --temp 1.0 --jinja",
            exe.display(),
            lab.join("models/other/ling.gguf").display()
        );
        assert_eq!(preview, expected);
        assert_eq!(app.get_issues().row_count(), 3);
    }
    // A clean profile has nothing to save: the Save button is disabled and the file is untouched.
    let save_button = find_role(&ui, AccessibleRole::Button, "Save Profile").expect("save button");
    assert_eq!(save_button.accessible_enabled(), Some(false));
    click(&ui, "Save Profile");
    let untouched: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(lab.join("profiles/agent-model.json")).unwrap()).unwrap();
    assert_eq!(untouched["options"]["flash_attn"], true);
    save_png(&ui, "11_issues_and_agent_profile.png");

    // After an edit and save, values are normalized to the schema types (bool -> "on", 1 -> 1.0)
    // and all other values/extra args are preserved.
    type_into(&ui, "Port", "8095");
    click(&ui, "Save Profile");
    assert_eq!(h.app().get_error_save(), "", "save error: {}", h.app().get_error_save());
    let agent_saved: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(lab.join("profiles/agent-model.json")).unwrap()).unwrap();
    assert_eq!(agent_saved["port"], 8095);
    assert_eq!(agent_saved["host"], "localhost");
    assert_eq!(agent_saved["options"]["flash_attn"], "on");
    assert_eq!(agent_saved["options"]["temperature"], 1.0);
    assert_eq!(agent_saved["options"]["ctx_size"], 4096);
    assert_eq!(agent_saved["extra_args"], serde_json::json!(["--jinja"]));

    // Fix the broken files on disk and refresh: issues disappear.
    fs::remove_file(lab.join("profiles/broken.json")).unwrap();
    fs::remove_file(lab.join("profiles/wrong-id.json")).unwrap();
    fs::remove_file(lab.join("profiles/bad-option.json")).unwrap();
    click(&ui, "Refresh");
    assert_eq!(h.app().get_issues().row_count(), 0);

    // The watcher callback path is the same as manual refresh (invoked from the notify thread
    // through Actions.external-refresh); simulate it directly.
    fs::write(
        lab.join("profiles/from-watcher.json"),
        r#"{"schema_version":1,"id":"from-watcher","name":"From Watcher","backend":"lab-llama-cpp","model":"models/qwen.gguf","port":8093}"#,
    )
    .unwrap();
    h.ctl.borrow_mut().on_external_refresh_for_test();
    assert_eq!(h.app().get_profiles().row_count(), 3);
    {
        // The currently open draft (agent-model) has unsaved local edits: an external
        // refresh keeps them untouched. Reverting discards them and reloads the file.
        type_into(&ui, "Option alias", "my-agent");
        let agent_path = lab.join("profiles/agent-model.json");
        let mut value: serde_json::Value = serde_json::from_str(&fs::read_to_string(&agent_path).unwrap()).unwrap();
        value["port"] = serde_json::json!(9000);
        fs::write(&agent_path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
        h.ctl.borrow_mut().on_external_refresh_for_test();
        assert_eq!(h.app().get_issues().row_count(), 0);
        assert!(h.app().get_draft_dirty());
        assert_eq!(h.app().get_draft_port(), "8095");
        assert!(h.app().get_command_preview().contains("--alias my-agent"));
        click(&ui, "Revert"); // discards local edits, reloads from disk (port 9000)
        assert!(!h.app().get_draft_dirty());
        assert_eq!(h.app().get_draft_port(), "9000");
        assert!(h.app().get_command_preview().contains("--port 9000"));
        assert!(!h.app().get_command_preview().contains("my-agent"));
    }

    // ---------- Workspace change with full refresh ----------
    let lab2 = tmp.path().join("lab2");
    setup_lab(&lab2);
    fs::create_dir_all(lab2.join("backends")).unwrap();
    fs::create_dir_all(lab2.join("profiles")).unwrap();
    fs::write(
        lab2.join("backends/lab2-backend.json"),
        serde_json::json!({
            "schema_version": 1, "id": "lab2-backend", "name": "Workspace 2 backend",
            "adapter": ADAPTER_ID, "directory": lab2.join("llama.cpp/bin").to_string_lossy()
        }).to_string(),
    )
    .unwrap();
    fs::write(
        lab2.join("profiles/second-ws.json"),
        serde_json::json!({
            "schema_version": 1, "id": "second-ws", "name": "Second Workspace Profile",
            "backend": "lab2-backend", "model": lab2.join("models/qwen.gguf").to_string_lossy(), "port": 8099
        }).to_string(),
    )
    .unwrap();

    // Switching to an unusable folder fails gracefully and keeps the current workspace.
    click(&ui, "Settings");
    let missing = tmp.path().join("nope");
    h.ctl.borrow_mut().switch_workspace(&missing);
    assert_eq!(h.ctl.borrow().workspace_root_for_test().unwrap(), lab);
    assert!(h.app().get_settings_error().contains("does not exist"), "{}", h.app().get_settings_error());
    assert!(h.app().get_settings_open());
    click(&ui, "Close");

    h.ctl.borrow_mut().switch_workspace(&lab2);
    {
        let app = h.app();
        assert_eq!(app.get_workspace_path(), lab2.to_string_lossy().as_ref());
        assert_eq!(app.get_profiles().row_count(), 1);
        assert_eq!(app.get_profiles().row_data(0).unwrap().id, "second-ws");
        assert_eq!(app.get_issues().row_count(), 0);
        assert!(!app.get_editor_open());
        assert_eq!(app.get_draft_id(), "");
        assert_eq!(app.get_watcher_state(), "on");
    }
    let bootstrap: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(config_dir.join("bootstrap.json")).unwrap()).unwrap();
    assert_eq!(bootstrap["workspace"], lab2.to_string_lossy().as_ref());
    save_png(&ui, "12_second_workspace.png");

    // ---------- Deleting a Local Backend still referenced by a profile ----------
    click(&ui, "Settings");
    click(&ui, "Delete Local Backend");
    assert!(h.app().get_confirm_open());
    assert!(h.app().get_confirm_message().contains("Second Workspace Profile"), "{}", h.app().get_confirm_message());
    click(&ui, "Delete Backend");
    assert!(!lab2.join("backends/lab2-backend.json").exists());
    assert_eq!(h.app().get_backends().row_count(), 0);
    // The referencing profile is now invalid: excluded from the list and reported as an issue.
    assert_eq!(h.app().get_profiles().row_count(), 0);
    assert_eq!(h.app().get_issues().row_count(), 1);
    assert!(
        h.app().get_issues().row_data(0).unwrap().text.contains("Local Backend \"lab2-backend\" was not found"),
        "{}", h.app().get_issues().row_data(0).unwrap().text
    );
    click(&ui, "Close");
    save_png(&ui, "14_issue_after_backend_delete.png");
}

#[test]
fn ui_first_launch_and_saved_workspace_edge_cases() {
    let tmp = tempfile::tempdir().unwrap();
    let lab = tmp.path().join("fresh-lab");
    setup_lab(&lab);
    let config_dir = tmp.path().join("config");

    // 1) First launch without any bootstrap: the chooser opens with the proposed folder.
    {
        let h = Harness::start(&config_dir, Some(&lab));
        let app = h.app();
        assert!(app.get_show_chooser());
        assert_eq!(app.get_chooser_title(), "Welcome to llamanager");
        assert_eq!(app.get_chooser_path(), lab.to_string_lossy().as_ref());
        assert_eq!(app.get_chooser_reason(), "");
        // Fresh folder (no settings.json yet) is initialized on confirm.
        click(&h.ui, "Use This Workspace");
        assert!(!h.app().get_show_chooser());
        assert!(lab.join("settings.json").exists());
        assert!(lab.join("profiles").is_dir());
    }

    // 2) Bootstrap points to a workspace that no longer exists -> chooser shows the reason.
    fs::remove_dir_all(&lab).unwrap();
    {
        let h = Harness::start(&config_dir, None);
        let app = h.app();
        assert!(app.get_show_chooser());
        assert_eq!(app.get_chooser_title(), "Choose a workspace");
        assert!(app.get_chooser_reason().contains("not usable"), "{}", app.get_chooser_reason());
        assert!(app.get_chooser_reason().contains("does not exist"), "{}", app.get_chooser_reason());
        assert_eq!(app.get_chooser_path(), lab.to_string_lossy().as_ref());
        save_png(&h.ui, "13_chooser_invalid_saved_workspace.png");
        // Choosing a valid folder recovers without restarting.
        let lab_b = tmp.path().join("lab-b");
        setup_lab(&lab_b);
        type_into(&h.ui, "Workspace path", &lab_b.to_string_lossy());
        click(&h.ui, "Use This Workspace");
        assert!(!h.app().get_show_chooser());
        assert_eq!(h.app().get_workspace_path(), lab_b.to_string_lossy().as_ref());
    }

    // 3) Corrupt bootstrap file -> chooser with a warning, usable again after choosing.
    fs::write(config_dir.join("bootstrap.json"), "{ broken").unwrap();
    {
        let h = Harness::start(&config_dir, Some(&lab));
        assert!(h.app().get_show_chooser());
        assert!(h.app().get_chooser_reason().contains("Invalid bootstrap file"), "{}", h.app().get_chooser_reason());
        let lab_c = tmp.path().join("lab-c");
        setup_lab(&lab_c);
        type_into(&h.ui, "Workspace path", &lab_c.to_string_lossy());
        click(&h.ui, "Use This Workspace");
        assert!(!h.app().get_show_chooser());
        let bootstrap: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(config_dir.join("bootstrap.json")).unwrap()).unwrap();
        assert_eq!(bootstrap["workspace"], lab_c.to_string_lossy().as_ref());
    }
}

// ---------------------------------------------------------------------------------------
// D2: process execution — Start / Stop / Restart, uptime, occupied port dialog, external kill
// ---------------------------------------------------------------------------------------

const FAKE_MLX_PY: &str = r#"#!/usr/bin/env python3
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if len(sys.argv) >= 3 and sys.argv[1] == "-c":
    print("0.8.6")
    sys.exit(0)

args = sys.argv[1:]
def arg(name, default=None):
    try:
        return args[args.index(name) + 1]
    except ValueError:
        return default

host = arg("--host", "127.0.0.1")
port = int(arg("--port", "8080"))
log_path = os.environ.get("FAKE_MLX_REQUEST_LOG", "")

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def send_body(self, code, body, content_type="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path == "/health":
            self.send_body(200, '{"status":"healthy","model_ready":true}')
        elif self.path == "/v1/models":
            self.send_body(200, '{"object":"list","data":[{"id":"models/minicpm5-15b-mlx","object":"model"}]}')
        else:
            self.send_body(404, '{}')
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(raw.decode("utf-8", "replace") + "\n")
        if self.path == "/v1/chat/completions":
            chunks = [
                'data: {"choices":[{"index":0,"delta":{"content":"MLX reply"},"finish_reason":null}]}\n\n',
                'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}\n\n',
                'data: [DONE]\n\n',
            ]
            self.send_body(200, "".join(chunks), "text/event-stream")
        else:
            self.send_body(404, '{}')
    def log_message(self, fmt, *a):
        pass

ThreadingHTTPServer.allow_reuse_address = True
ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer((host, port), Handler).serve_forever()
"#;

const FAKE_SERVER_PY: &str = r#"import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
def arg(name, default=None):
    return args[args.index(name) + 1] if name in args else default

host = arg('--host', '127.0.0.1')
port = int(arg('--port', '8080'))

class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def do_GET(self):
        if self.path == '/health':
            body = b'{"status":"ok"}'
            self.send_response(200)
        else:
            body = b'{}'
            self.send_response(404)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, fmt, *a):
        pass

ThreadingHTTPServer.allow_reuse_address = True
ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer((host, port), Handler).serve_forever()
"#;

fn python_for_fake_server() -> Option<String> {
    for candidate in ["/usr/bin/python3", "/opt/homebrew/bin/python3", "python3"] {
        let ok = std::process::Command::new(candidate)
            .arg("--version")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if ok {
            return Some(candidate.to_string());
        }
    }
    None
}

fn free_loopback_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    port
}

/// Replaces the fake `llama-server` script atomically (no process is running when called).
fn write_llama_script(bin: &Path, body: &str) {
    let exe = bin.join(LlamaCppAdapter::executable_file_name());
    let tmp = bin.join(".llama-server.tmp");
    fs::write(&tmp, body).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755)).unwrap();
    }
    fs::rename(&tmp, &exe).unwrap();
}

fn pid_alive(pid: u32) -> bool {
    // SAFETY: signal 0 only probes for the existence of the process.
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

fn wait_pid_gone(pid: u32, timeout: std::time::Duration) -> bool {
    let start = std::time::Instant::now();
    while start.elapsed() < timeout {
        if !pid_alive(pid) {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    !pid_alive(pid)
}

/// Kills any process a test started that is still alive when the test ends (even on panic).
struct PidGuard {
    pids: Vec<u32>,
}

impl PidGuard {
    fn new() -> Self {
        Self { pids: Vec::new() }
    }

    fn track(&mut self, pid: u32) {
        if !self.pids.contains(&pid) {
            self.pids.push(pid);
        }
    }
}

impl Drop for PidGuard {
    fn drop(&mut self) {
        for &pid in &self.pids {
            if pid_alive(pid) {
                // SAFETY: plain kill(2) of a process started by this test.
                unsafe {
                    libc::kill(pid as i32, libc::SIGKILL);
                }
            }
        }
    }
}

/// Advances mock time so the periodic runtime timer fires (production tick path), then waits
/// a little real time for the monitor threads to make progress, until `cond` holds.
fn pump_until(timeout: std::time::Duration, mut cond: impl FnMut() -> bool) -> bool {
    let start = std::time::Instant::now();
    loop {
        testing::mock_elapsed_time(std::time::Duration::from_millis(500));
        if cond() {
            return true;
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(40));
    }
}

fn parse_uptime(text: &str) -> u32 {
    let parts: Vec<u32> = text.split(':').map(|p| p.parse::<u32>().unwrap_or(0)).collect();
    assert_eq!(parts.len(), 3, "unexpected uptime format: {text:?}");
    parts[0] * 3600 + parts[1] * 60 + parts[2]
}

fn runtime_pid(app: &App<'_>) -> Option<u32> {
    let text = app.get_runtime_pid().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text.parse::<u32>().unwrap_or_else(|_| panic!("PID should be numeric, got {text:?}")))
    }
}

fn profile_row_by_id(app: &App<'_>, id: &str) -> Option<crate::ProfileRow> {
    let rows = app.get_profiles();
    (0..rows.row_count()).filter_map(|i| rows.row_data(i)).find(|row| row.id == id)
}

#[test]
fn ui_process_execution_flow() {
    if !cfg!(unix) {
        return;
    }
    let Some(python) = python_for_fake_server() else {
        eprintln!("skipping UI process test: python3 is needed for the fake health server");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let lab = tmp.path().join("lab");
    let bin = lab.join("llama.cpp/bin");
    fs::create_dir_all(&bin).unwrap();
    fs::create_dir_all(lab.join("models")).unwrap();
    fs::write(lab.join("models/qwen.gguf"), vec![7u8; 4096]).unwrap();
    fs::write(bin.join("fake_server.py"), FAKE_SERVER_PY).unwrap();
    // Phase 1 fake: a process that never listens (state stays `starting`).
    write_llama_script(&bin, "#!/bin/sh\nexec /bin/sleep 300\n");
    let port = free_loopback_port();
    let model_path = lab.join("models/qwen.gguf");

    fs::create_dir_all(lab.join("backends")).unwrap();
    fs::create_dir_all(lab.join("profiles")).unwrap();
    fs::write(
        lab.join("backends/lab-llama-cpp.json"),
        serde_json::json!({
            "schema_version": 1, "id": "lab-llama-cpp", "name": "Lab llama.cpp",
            "adapter": ADAPTER_ID, "directory": bin.to_string_lossy()
        }).to_string(),
    )
    .unwrap();
    let profile_path = lab.join("profiles/qwen-ui.json");
    fs::write(
        &profile_path,
        serde_json::json!({
            "schema_version": 1, "id": "qwen-ui", "name": "Qwen UI Test",
            "backend": "lab-llama-cpp", "model": model_path.to_string_lossy(),
            "host": "127.0.0.1", "port": port,
            "options": { "alias": "qwen-ui", "ctx_size": 2048 }, "extra_args": []
        }).to_string(),
    )
    .unwrap();

    let config_dir = tmp.path().join("config");
    let h = Harness::start(&config_dir, Some(&lab));
    let ui = Rc::clone(&h.ui);
    let mut guard = PidGuard::new();

    click(&ui, "Use This Workspace");
    assert!(!h.app().get_show_chooser());
    {
        let row = profile_row_by_id(&h.app(), "qwen-ui").expect("profile row");
        assert_eq!(row.status, "stopped");
        assert_eq!(row.runtime, "");
        assert_eq!(row.subtitle, format!("Lab llama.cpp · 127.0.0.1:{port}"));
    }

    // ---------- A new (unsaved) profile cannot be started ----------
    click(&ui, "New Profile");
    {
        let app = h.app();
        assert!(app.get_draft_is_new());
        assert_eq!(app.get_runtime_state(), "stopped");
        assert!(!app.get_can_start() && !app.get_can_stop() && !app.get_can_restart());
        assert!(app.get_runtime_note().contains("Save the profile"), "{}", app.get_runtime_note());
    }
    click_nth(&ui, "Qwen UI Test", 0);

    // ---------- Start a silent process: starting → PID + uptime → Stop → stopped ----------
    {
        let app = h.app();
        assert_eq!(app.get_draft_id(), "qwen-ui");
        assert_eq!(app.get_runtime_state(), "stopped");
        assert_eq!(app.get_runtime_address(), format!("127.0.0.1:{port}"));
        assert!(app.get_can_start());
        assert!(!app.get_can_stop());
        assert!(!app.get_can_restart());
    }
    click(&ui, "Start");
    assert!(
        pump_until(std::time::Duration::from_secs(5), || h.app().get_runtime_state() == "starting"),
        "expected starting state, got {:?}",
        h.app().get_runtime_state()
    );
    let pid_starting = runtime_pid(&h.app()).expect("PID shown while starting");
    guard.track(pid_starting);
    {
        let app = h.app();
        assert!(app.get_can_stop());
        assert!(!app.get_can_start());
        assert!(!app.get_can_restart());
        assert_eq!(app.get_runtime_address(), format!("127.0.0.1:{port}"));
        let row = profile_row_by_id(&app, "qwen-ui").unwrap();
        assert_eq!(row.status, "starting");
        assert!(row.runtime.contains(&format!("PID {pid_starting}")), "row runtime: {}", row.runtime);
    }
    let uptime_a = parse_uptime(h.app().get_runtime_uptime().as_str());
    assert!(
        pump_until(std::time::Duration::from_secs(5), || {
            parse_uptime(h.app().get_runtime_uptime().as_str()) > uptime_a
        }),
        "uptime should keep increasing: {:?}",
        h.app().get_runtime_uptime()
    );
    save_png(&ui, "15_runtime_starting.png");

    click(&ui, "Stop");
    // Stop is reflected immediately and the process is reaped by the monitor thread.
    assert!(
        pump_until(std::time::Duration::from_secs(6), || h.app().get_runtime_state() == "stopped"),
        "expected stopped state, got {:?} ({})",
        h.app().get_runtime_state(),
        h.app().get_runtime_error()
    );
    assert!(wait_pid_gone(pid_starting, std::time::Duration::from_secs(3)), "stopped process still alive");
    {
        let app = h.app();
        assert_eq!(app.get_runtime_pid(), "");
        assert_eq!(app.get_runtime_uptime(), "");
        assert_eq!(app.get_runtime_error(), "");
        assert!(app.get_can_start());
        assert!(!app.get_can_stop());
        assert!(!app.get_can_restart());
        let row = profile_row_by_id(&app, "qwen-ui").unwrap();
        assert_eq!(row.status, "stopped");
        assert_eq!(row.runtime, "");
    }

    // ---------- Occupied port (unknown process): Start blocked, dialog, cancel changes nothing ----------
    // Phase 2 fake: answers `GET /health` with 200, so the profile reaches `running`.
    write_llama_script(
        &bin,
        &format!("#!/bin/sh\nexec {python} \"$(dirname \"$0\")/fake_server.py\" \"$@\"\n"),
    );
    let listener = std::net::TcpListener::bind(("127.0.0.1", port)).unwrap();
    let profile_before = fs::read_to_string(&profile_path).unwrap();

    click(&ui, "Start");
    {
        let app = h.app();
        assert!(app.get_port_conflict_open(), "port conflict dialog must open");
        assert_eq!(app.get_port_conflict_address(), format!("127.0.0.1:{port}"));
        let occupier = app.get_port_conflict_occupier().to_string();
        assert!(occupier.contains("unknown process"), "occupier: {occupier}");
        assert!(occupier.contains(&format!("127.0.0.1:{port}")), "occupier: {occupier}");
        assert!(app.get_port_conflict_message().contains("Qwen UI Test"), "{}", app.get_port_conflict_message());
        assert!(app.get_port_conflict_label().starts_with("Use Port "), "{}", app.get_port_conflict_label());
        assert_eq!(app.get_runtime_state(), "stopped", "nothing was started");
    }
    save_png(&ui, "16_port_conflict.png");
    let label = h.app().get_port_conflict_label().to_string();
    let proposed: u16 = label
        .trim_start_matches("Use Port ")
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .expect("proposed port in the confirm label");
    assert_ne!(proposed, port);
    assert!(
        llamanager_core::port::is_port_free("127.0.0.1", proposed),
        "proposed port {proposed} must be free"
    );
    assert_eq!(fs::read_to_string(&profile_path).unwrap(), profile_before, "dialog alone changes nothing");

    // Cancel: dialog closes, profile JSON and draft are untouched, nothing starts.
    click(&ui, "Cancel");
    {
        let app = h.app();
        assert!(!app.get_port_conflict_open());
        assert_eq!(app.get_runtime_state(), "stopped");
        assert_eq!(app.get_draft_port(), port.to_string());
        assert_eq!(app.get_runtime_address(), format!("127.0.0.1:{port}"));
    }
    assert_eq!(fs::read_to_string(&profile_path).unwrap(), profile_before, "cancel changes nothing");

    // ---------- Confirm: port updated + persisted, then the profile starts and runs ----------
    click(&ui, "Start");
    assert!(h.app().get_port_conflict_open());
    let label = h.app().get_port_conflict_label().to_string();
    click(&ui, &label);
    assert!(!h.app().get_port_conflict_open(), "dialog closes after confirm");
    let on_disk: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&profile_path).unwrap()).unwrap();
    assert_eq!(on_disk["port"], serde_json::json!(proposed), "new port persisted to the profile JSON");
    assert_eq!(h.app().get_draft_port(), proposed.to_string(), "editor reflects the saved port");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "running"),
        "expected running state, got {:?} ({})",
        h.app().get_runtime_state(),
        h.app().get_runtime_error()
    );
    let pid_running = runtime_pid(&h.app()).expect("PID while running");
    guard.track(pid_running);
    assert_ne!(pid_running, pid_starting);
    {
        let app = h.app();
        assert_eq!(app.get_runtime_address(), format!("127.0.0.1:{proposed}"));
        assert!(!app.get_runtime_uptime().is_empty());
        assert_eq!(app.get_runtime_error(), "");
        assert_eq!(app.get_runtime_note(), "");
        assert!(app.get_can_stop() && app.get_can_restart());
        assert!(!app.get_can_start());
        let row = profile_row_by_id(&app, "qwen-ui").unwrap();
        assert_eq!(row.status, "running");
        assert_eq!(row.subtitle, format!("Lab llama.cpp · 127.0.0.1:{proposed}"));
        assert!(row.runtime.contains(&format!("PID {pid_running} · up ")), "row runtime: {}", row.runtime);
    }
    // Uptime keeps ticking while running.
    let uptime_b = parse_uptime(h.app().get_runtime_uptime().as_str());
    assert!(
        pump_until(std::time::Duration::from_secs(5), || {
            parse_uptime(h.app().get_runtime_uptime().as_str()) > uptime_b
        }),
        "uptime should increase while running"
    );
    // The fake server answers the same health endpoint the adapter probes.
    assert!(std::net::TcpStream::connect(("127.0.0.1", proposed)).is_ok());
    save_png(&ui, "17_runtime_running.png");

    // ---------- Unsaved edits disable Start/Restart but Stop stays available ----------
    type_into(&ui, "Port", "8099");
    {
        let app = h.app();
        assert!(app.get_draft_dirty());
        assert!(!app.get_can_start());
        assert!(!app.get_can_restart());
        assert!(app.get_can_stop(), "Stop must work even with unsaved edits");
        assert!(app.get_runtime_note().contains("Unsaved changes"), "{}", app.get_runtime_note());
        assert_eq!(app.get_runtime_state(), "running", "editing the draft must not disturb the process");
    }
    click(&ui, "Revert");
    {
        let app = h.app();
        assert!(!app.get_draft_dirty());
        assert_eq!(app.get_draft_port(), proposed.to_string());
        assert!(app.get_can_restart());
    }

    // ---------- Refresh (watcher reload) keeps the running process tracked ----------
    fs::write(
        lab.join("profiles/other.json"),
        serde_json::json!({
            "schema_version": 1, "id": "other", "name": "Other Profile",
            "backend": "lab-llama-cpp", "model": model_path.to_string_lossy(),
            "host": "127.0.0.1", "port": proposed
        }).to_string(),
    )
    .unwrap();
    // Same code path as the debounced filesystem watcher (Actions.external-refresh).
    h.ctl.borrow_mut().on_external_refresh_for_test();
    {
        let app = h.app();
        assert_eq!(app.get_profiles().row_count(), 2);
        let row = profile_row_by_id(&app, "qwen-ui").unwrap();
        assert_eq!(row.status, "running", "running state must survive a watcher reload");
        assert!(row.runtime.contains(&format!("PID {pid_running}")));
        assert_eq!(app.get_runtime_state(), "running");
        assert_eq!(runtime_pid(&app), Some(pid_running));
    }

    // ---------- Occupied port by a known running profile: the dialog names it ----------
    click_nth(&ui, "Other Profile", 0);
    assert_eq!(h.app().get_draft_id(), "other");
    assert_eq!(h.app().get_runtime_state(), "stopped");
    click(&ui, "Start");
    {
        let app = h.app();
        assert!(app.get_port_conflict_open(), "starting a second profile on the same port is blocked");
        let occupier = app.get_port_conflict_occupier().to_string();
        assert!(occupier.contains("Qwen UI Test"), "occupier should name the running profile: {occupier}");
        assert!(occupier.contains("qwen-ui"), "{occupier}");
        assert!(occupier.contains("running"), "{occupier}");
        assert!(occupier.contains(&format!("PID {pid_running}")), "{occupier}");
    }
    save_png(&ui, "18_port_conflict_known_profile.png");
    let other_before = fs::read_to_string(lab.join("profiles/other.json")).unwrap();
    click(&ui, "Cancel");
    assert_eq!(fs::read_to_string(lab.join("profiles/other.json")).unwrap(), other_before);
    assert_eq!(h.app().get_runtime_state(), "stopped");
    // Clean up the second profile and go back to the running one.
    fs::remove_file(lab.join("profiles/other.json")).unwrap();
    drop(listener);
    click(&ui, "Refresh");
    assert_eq!(h.app().get_profiles().row_count(), 1);
    click_nth(&ui, "Qwen UI Test", 0);
    assert_eq!(h.app().get_draft_id(), "qwen-ui");
    assert_eq!(h.app().get_runtime_state(), "running");

    // ---------- External kill → error (non-fatal, with exit signal) ----------
    // SAFETY: plain kill(2) of the process started by this test.
    unsafe {
        libc::kill(pid_running as i32, libc::SIGKILL);
    }
    assert!(
        pump_until(std::time::Duration::from_secs(6), || h.app().get_runtime_state() == "error"),
        "external kill should surface as error, got {:?}",
        h.app().get_runtime_state()
    );
    {
        let app = h.app();
        let error = app.get_runtime_error().to_string();
        assert!(error.contains("signal 9") && error.contains("SIGKILL"), "error: {error}");
        assert_eq!(app.get_runtime_pid(), "");
        assert_eq!(app.get_runtime_uptime(), "");
        assert!(app.get_can_start(), "Start is available again after an error");
        assert!(app.get_can_restart());
        assert!(app.get_can_stop(), "Stop clears the error state");
        let row = profile_row_by_id(&app, "qwen-ui").unwrap();
        assert_eq!(row.status, "error");
        assert!(row.runtime.contains("SIGKILL"), "row runtime: {}", row.runtime);
    }
    save_png(&ui, "19_runtime_error.png");

    // ---------- Start again from error ----------
    click(&ui, "Start");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || {
            h.app().get_runtime_state() == "running" && runtime_pid(&h.app()).is_some_and(|p| p != pid_running)
        }),
        "expected running after restarting from error, got {:?} ({})",
        h.app().get_runtime_state(),
        h.app().get_runtime_error()
    );
    let pid_second = runtime_pid(&h.app()).unwrap();
    guard.track(pid_second);

    // ---------- Restart while running: graceful stop + start with a new PID ----------
    click(&ui, "Restart");
    assert!(
        pump_until(std::time::Duration::from_secs(12), || {
            h.app().get_runtime_state() == "running"
                && runtime_pid(&h.app()).is_some_and(|p| p != pid_second)
        }),
        "restart should end in running with a new PID, got {:?} (pid {:?})",
        h.app().get_runtime_state(),
        h.app().get_runtime_pid()
    );
    let pid_third = runtime_pid(&h.app()).unwrap();
    guard.track(pid_third);
    assert_ne!(pid_third, pid_second);
    assert!(wait_pid_gone(pid_second, std::time::Duration::from_secs(3)), "old process should be gone after restart");
    assert_eq!(h.app().get_runtime_address(), format!("127.0.0.1:{proposed}"));

    // ---------- Stop: process terminated, state stopped, port free ----------
    click(&ui, "Stop");
    assert!(
        pump_until(std::time::Duration::from_secs(8), || h.app().get_runtime_state() == "stopped"),
        "expected stopped, got {:?} ({})",
        h.app().get_runtime_state(),
        h.app().get_runtime_error()
    );
    assert!(wait_pid_gone(pid_third, std::time::Duration::from_secs(3)));
    assert_eq!(h.app().get_runtime_pid(), "");
    assert!(h.app().get_can_start());
    let mut port_free = false;
    for _ in 0..40 {
        if llamanager_core::port::is_port_free("127.0.0.1", proposed) {
            port_free = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(port_free, "port {proposed} should be released after Stop");

    // ---------- Deleting a running profile stops its process first ----------
    click(&ui, "Start");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "running"),
        "profile did not start before the delete check"
    );
    let pid_fourth = runtime_pid(&h.app()).unwrap();
    guard.track(pid_fourth);
    click(&ui, "Delete");
    assert!(h.app().get_confirm_open());
    assert!(
        h.app().get_confirm_message().contains("will be stopped first"),
        "delete confirmation should mention stopping the process: {}",
        h.app().get_confirm_message()
    );
    click(&ui, "Delete Profile");
    assert!(!profile_path.exists());
    assert_eq!(h.app().get_profiles().row_count(), 0);
    assert!(!h.app().get_editor_open());
    assert!(wait_pid_gone(pid_fourth, std::time::Duration::from_secs(11)), "deleting a running profile must stop its process");
}

// ---------------------------------------------------------------------------------------
// D3: process discovery, adoption, temporary profiles, conflicts, register, restart-app
// ---------------------------------------------------------------------------------------

/// The real `fake-llama-server` fixture binary built by `cargo test --workspace` next to the
/// UI test executable (`target/debug/fake-llama-server`).
fn fake_llama_server_binary() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    // The test executable lives somewhere under the Cargo target profile directory (e.g.
    // target/debug/deps/llamanager-<hash>, or target/debug/build/llamanager/<hash>/out/...):
    // climb the ancestors up to the profile directory and look for the fixture binary there.
    for ancestor in exe.ancestors().skip(1) {
        for name in ["fake-llama-server", "fake-llama-server.exe"] {
            let candidate = ancestor.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        if ancestor.file_name().is_some_and(|n| n == "target") {
            break;
        }
    }
    let fallback = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()?
        .join("target/debug/fake-llama-server");
    fallback.is_file().then_some(fallback)
}

/// Copies the fixture binary into the fake lab as `<lab>/llama.cpp/bin/llama-server` so the
/// OS reports it as a real executable matching the Local Backend.
fn install_fake_llama(bin: &Path) -> bool {
    let Some(source) = fake_llama_server_binary() else { return false };
    fs::create_dir_all(bin).unwrap();
    let target = bin.join(LlamaCppAdapter::executable_file_name());
    fs::copy(&source, &target).expect("copy fake-llama-server into the lab");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&target, fs::Permissions::from_mode(0o755)).unwrap();
    }
    true
}

fn wait_http_health(port: u16, timeout: std::time::Duration) -> bool {
    let start = std::time::Instant::now();
    loop {
        if matches!(
            llamanager_core::http::get_status("127.0.0.1", port, "/health", std::time::Duration::from_millis(500)),
            Ok(200)
        ) {
            return true;
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
}

fn wait_port_released(port: u16, timeout: std::time::Duration) -> bool {
    let start = std::time::Instant::now();
    while start.elapsed() < timeout {
        if llamanager_core::port::is_port_free("127.0.0.1", port) {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    llamanager_core::port::is_port_free("127.0.0.1", port)
}

/// An externally started process (not spawned through the app) that is killed and reaped when
/// the test ends, even on panic.
struct ExternalProcess {
    child: Option<std::process::Child>,
    pid: u32,
}

impl ExternalProcess {
    fn spawn(exe: &Path, args: &[String], cwd: &Path) -> Self {
        let child = std::process::Command::new(exe)
            .args(args)
            .current_dir(cwd)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn external fake llama-server");
        let pid = child.id();
        Self { child: Some(child), pid }
    }

    /// Waits for the process to exit and reaps it (no zombie left behind).
    fn wait_gone(&mut self, timeout: std::time::Duration) -> bool {
        let Some(child) = self.child.as_mut() else { return true };
        let start = std::time::Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(_)) => {
                    self.child = None;
                    return true;
                }
                Ok(None) => {}
                Err(_) => return false,
            }
            if start.elapsed() >= timeout {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    }
}

impl Drop for ExternalProcess {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// External argv of the fake llama-server (normally built by the real adapter; these tests
/// only need the flags to be canonicalized, and the fake server ignores the rest).
fn fake_args(model: &Path, host: &str, port: u16, alias: &str, ctx: i64, extra: &[&str]) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "-m".into(), model.to_string_lossy().into_owned(),
        "--host".into(), host.into(),
        "--port".into(), port.to_string(),
        "--alias".into(), alias.into(),
        "-c".into(), ctx.to_string(),
        "-ngl".into(), "99".into(),
        "-np".into(), "1".into(),
        "--no-jinja".into(),
    ];
    args.extend(extra.iter().map(|s| s.to_string()));
    args
}

fn temp_row_for_pid(app: &App<'_>, pid: u32) -> Option<crate::ProfileRow> {
    profile_row_by_id(app, &format!("__temp__{pid}"))
}

#[test]
fn ui_discovery_temporary_profiles_conflicts_register_and_restart_app() {
    if !cfg!(unix) {
        return;
    }
    if fake_llama_server_binary().is_none() {
        eprintln!("skipping D3 UI test: target/debug/fake-llama-server not built (run `cargo test --workspace`)");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let lab = tmp.path().join("lab");
    let bin = lab.join("llama.cpp/bin");
    assert!(install_fake_llama(&bin), "fixture binary must be available");
    let exe = bin.join(LlamaCppAdapter::executable_file_name());
    fs::create_dir_all(lab.join("models")).unwrap();
    let model_path = lab.join("models/qwen-d3.gguf");
    fs::write(&model_path, vec![7u8; 4096]).unwrap();
    // The LaunchSpec / registered profile uses the canonical model path (symlinks resolved).
    let model_canonical = fs::canonicalize(&model_path).unwrap().to_string_lossy().into_owned();
    fs::create_dir_all(lab.join("backends")).unwrap();
    fs::create_dir_all(lab.join("profiles")).unwrap();
    fs::write(
        lab.join("backends/lab-llama-cpp.json"),
        serde_json::json!({
            "schema_version": 1, "id": "lab-llama-cpp", "name": "Lab llama.cpp",
            "adapter": ADAPTER_ID, "directory": bin.to_string_lossy()
        }).to_string(),
    )
    .unwrap();
    let write_profile = |id: &str, name: &str, host: &str, port: u16, alias: &str, ctx: i64, extra: Vec<&str>| {
        fs::write(
            lab.join(format!("profiles/{id}.json")),
            serde_json::json!({
                "schema_version": 1, "id": id, "name": name,
                "backend": "lab-llama-cpp", "model": model_path.to_string_lossy(),
                "host": host, "port": port,
                "options": { "alias": alias, "ctx_size": ctx, "n_gpu_layers": 99, "parallel": 1, "jinja": false },
                "extra_args": extra
            }).to_string(),
        )
        .unwrap();
    };
    let port1 = free_loopback_port();
    let port2 = loop {
        let p = free_loopback_port();
        if p != port1 { break p; }
    };
    write_profile("qwen-d3-ui", "Qwen D3 UI", "127.0.0.1", port1, "qwen-d3-ui", 2048, vec!["--no-webui"]);
    // A stopped saved profile at `localhost:<port2>`: conflicts with a temp process on 127.0.0.1.
    write_profile("conflict-saved", "Conflict Saved", "localhost", port2, "conflict-saved", 1024, vec![]);

    let config_dir = tmp.path().join("config");
    let mut guard = PidGuard::new();
    let mut externals: Vec<ExternalProcess> = Vec::new();

    let h = Harness::start(&config_dir, Some(&lab));
    let ui = Rc::clone(&h.ui);
    click(&ui, "Use This Workspace");
    assert!(!h.app().get_show_chooser());
    assert_eq!(h.app().get_profiles().row_count(), 2);
    assert_eq!(profile_row_by_id(&h.app(), "qwen-d3-ui").unwrap().status, "stopped");

    // ============ A. Exact adapter command launched OUTSIDE the app → saved profile running ============
    let registry = llamanager_core::adapter::AdapterRegistry::with_builtin();
    let ws = llamanager_core::store::load_workspace(&lab, &registry).unwrap();
    let saved_profile = ws.profile("qwen-d3-ui").unwrap().clone();
    let cmd = LlamaCppAdapter
        .build_command(&saved_profile, ws.backend("lab-llama-cpp").unwrap(), &ws.root)
        .unwrap();
    assert_eq!(cmd.program, exe, "the profile runs the same fake llama-server binary");
    let mut exact = ExternalProcess::spawn(&exe, &cmd.args, &bin);
    let exact_pid = exact.pid;
    assert!(wait_http_health(port1, std::time::Duration::from_secs(5)), "external exact server not ready");

    click(&ui, "Refresh");
    {
        let app = h.app();
        assert_eq!(app.get_profiles().row_count(), 2, "exact match: no temporary row");
        let row = profile_row_by_id(&app, "qwen-d3-ui").unwrap();
        assert_eq!(row.status, "running", "external process with the exact command is shown as the saved profile running");
        assert!(!row.temporary);
        assert!(!row.conflict);
        assert_eq!(row.subtitle, format!("Lab llama.cpp · 127.0.0.1:{port1}"));
        assert!(row.runtime.starts_with(&format!("PID {exact_pid} · up ")), "row runtime: {}", row.runtime);
        assert!(temp_row_for_pid(&app, exact_pid).is_none());
        assert!(app.get_profiles().row_data(0).is_some());
    }
    click_nth(&ui, "Qwen D3 UI", 0);
    {
        let app = h.app();
        assert!(!app.get_temp_open());
        assert!(app.get_editor_open());
        assert_eq!(app.get_runtime_state(), "running");
        assert_eq!(runtime_pid(&app), Some(exact_pid), "adopted PID shown in the runtime bar");
        assert!(!app.get_runtime_uptime().is_empty());
        assert_eq!(app.get_runtime_address(), format!("127.0.0.1:{port1}"));
        assert!(app.get_can_stop() && app.get_can_restart());
        assert!(!app.get_can_start());
    }
    save_png(&ui, "20_d3_adopted_saved_profile.png");

    // Adopted process: Restart stops the external process and starts a supervised child.
    click(&ui, "Restart");
    assert!(
        pump_until(std::time::Duration::from_secs(15), || {
            h.app().get_runtime_state() == "running" && runtime_pid(&h.app()).is_some_and(|p| p != exact_pid)
        }),
        "restart of the adopted process did not reach running with a new PID: {:?} (pid {:?}, {})",
        h.app().get_runtime_state(),
        h.app().get_runtime_pid(),
        h.app().get_runtime_error()
    );
    let restarted_pid = runtime_pid(&h.app()).unwrap();
    guard.track(restarted_pid);
    assert!(exact.wait_gone(std::time::Duration::from_secs(5)), "old external process should have been stopped by Restart");
    // A reload still matches the restarted child to the same saved profile (no temp row).
    click(&ui, "Refresh");
    {
        let app = h.app();
        assert_eq!(app.get_profiles().row_count(), 2);
        let row = profile_row_by_id(&app, "qwen-d3-ui").unwrap();
        assert_eq!(row.status, "running");
        assert!(row.runtime.starts_with(&format!("PID {restarted_pid} · up ")), "row runtime: {}", row.runtime);
        assert_eq!(app.get_runtime_state(), "running");
    }
    // Stop the restarted process.
    click(&ui, "Stop");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "stopped"),
        "expected stopped, got {:?} ({})",
        h.app().get_runtime_state(),
        h.app().get_runtime_error()
    );
    assert!(wait_pid_gone(restarted_pid, std::time::Duration::from_secs(3)));
    guard.pids.clear();
    assert!(wait_port_released(port1, std::time::Duration::from_secs(5)), "port {port1} should be released");

    // ============ B. Unmatched external process → temporary profile + conflict + Register ============
    let temp_args = fake_args(&model_path, "127.0.0.1", port2, "ext-temp", 4096, &["--verbose"]);
    let temp2 = ExternalProcess::spawn(&exe, &temp_args, &bin);
    let temp2_pid = temp2.pid;
    assert!(wait_http_health(port2, std::time::Duration::from_secs(5)), "external temp server not ready");
    externals.push(temp2);

    click(&ui, "Refresh");
    {
        let app = h.app();
        assert_eq!(app.get_profiles().row_count(), 3, "2 saved + 1 temporary row");
        // No file was written for the temporary profile.
        let files: Vec<String> = fs::read_dir(lab.join("profiles")).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(files.len(), 2, "temporary profiles are not written to disk: {files:?}");
        assert!(!lab.join(format!("profiles/__temp__{temp2_pid}.json")).exists());

        let temp_row = temp_row_for_pid(&app, temp2_pid).expect("temporary row for the unmatched process");
        assert!(temp_row.temporary, "row must be marked temporary (dashed + badge)");
        assert_eq!(temp_row.id, format!("__temp__{temp2_pid}"));
        assert_eq!(temp_row.name, "ext-temp", "name deduced from the alias");
        assert_eq!(temp_row.status, "running");
        assert_eq!(temp_row.subtitle, format!("Lab llama.cpp · 127.0.0.1:{port2} · temporary"));
        assert!(temp_row.runtime.starts_with(&format!("PID {temp2_pid} · up ")), "row runtime: {}", temp_row.runtime);

        // Conflict: active temp 127.0.0.1:port2 vs stopped saved `localhost:port2`.
        assert!(temp_row.conflict, "temporary row must be highlighted as conflicting");
        assert!(temp_row.conflict_text.contains("conflict-saved"), "temp conflict text: {}", temp_row.conflict_text);
        let saved_row = profile_row_by_id(&app, "conflict-saved").unwrap();
        assert!(saved_row.conflict, "stopped saved profile row must be highlighted as conflicting");
        assert!(!saved_row.temporary);
        assert!(saved_row.conflict_text.contains("ext-temp") && saved_row.conflict_text.contains(&temp2_pid.to_string()), "saved conflict text: {}", saved_row.conflict_text);
        let other_row = profile_row_by_id(&app, "qwen-d3-ui").unwrap();
        assert!(!other_row.conflict && !other_row.temporary);
    }

    // Watcher reload (same code path as the debounced Filesystem watcher) keeps the temp row.
    h.ctl.borrow_mut().on_external_refresh_for_test();
    {
        let app = h.app();
        assert_eq!(app.get_profiles().row_count(), 3);
        let temp_row = temp_row_for_pid(&app, temp2_pid).expect("temp row survives a watcher reload");
        assert_eq!(temp_row.status, "running");
        assert!(temp_row.conflict);
        assert!(temp_row.runtime.starts_with(&format!("PID {temp2_pid} · up ")));
    }

    // Select the temporary row: read-only temporary detail with Stop / Register.
    click_nth(&ui, "ext-temp", 0);
    {
        let app = h.app();
        assert!(app.get_temp_open(), "temporary detail must open");
        assert!(!app.get_editor_open());
        assert_eq!(app.get_selected_id(), format!("__temp__{temp2_pid}"));
        assert_eq!(app.get_temp_id(), format!("__temp__{temp2_pid}"));
        assert_eq!(app.get_temp_name(), "ext-temp");
        assert_eq!(app.get_temp_state(), "running");
        assert_eq!(app.get_temp_pid(), temp2_pid.to_string());
        assert!(!app.get_temp_uptime().is_empty());
        assert_eq!(app.get_temp_address(), format!("127.0.0.1:{port2}"));
        assert!(app.get_temp_command().contains("--verbose"), "raw command: {}", app.get_temp_command());
        assert!(app.get_temp_command().contains("--alias ext-temp"));
        assert_eq!(app.get_temp_parse_error(), "");
        assert!(app.get_temp_conflict().contains("conflict-saved"), "temp conflict: {}", app.get_temp_conflict());
        assert!(app.get_can_temp_stop());
        assert!(app.get_can_temp_register());
        let fields = app.get_temp_fields();
        let fields: Vec<(String, String)> = (0..fields.row_count()).filter_map(|i| fields.row_data(i)).map(|f| (f.label.to_string(), f.value.to_string())).collect();
        let get = |label: &str| fields.iter().find(|(l, _)| l == label).map(|(_, v)| v.clone());
        assert!(get("Model").unwrap().ends_with("qwen-d3.gguf"), "{fields:?}");
        assert_eq!(get("Alias").as_deref(), Some("ext-temp"));
        assert_eq!(get("Port").as_deref(), Some(port2.to_string().as_str()));
        assert_eq!(get("ctx_size").as_deref(), Some("4096"));
        assert_eq!(get("n_gpu_layers").as_deref(), Some("99"));
        assert_eq!(get("jinja").as_deref(), Some("false"));
        assert_eq!(get("Extra args").as_deref(), Some("--verbose"));
    }
    save_png(&ui, "21_d3_temporary_conflict.png");

    // Register: opens the existing profile editor pre-filled (unsaved new draft).
    click(&ui, "Register");
    {
        let app = h.app();
        assert!(!app.get_temp_open(), "register closes the temporary detail");
        assert!(app.get_editor_open(), "the profile editor opens pre-filled");
        assert!(app.get_draft_is_new());
        assert!(app.get_draft_dirty());
        assert_eq!(app.get_draft_name(), "ext-temp");
        assert_eq!(app.get_draft_id(), "");
        assert_eq!(app.get_draft_model(), model_canonical.as_str(), "register pre-fills the canonical model path");
        assert_eq!(app.get_draft_host(), "127.0.0.1");
        assert_eq!(app.get_draft_port(), port2.to_string());
        assert!(app.get_error_save() == "");
        let options = app.get_options();
        let option_value = |key: &str| -> Option<String> {
            (0..options.row_count()).filter_map(|i| options.row_data(i)).find(|o| o.key == key).map(|o| o.value_text.to_string())
        };
        assert_eq!(option_value("ctx_size").as_deref(), Some("4096"));
        assert_eq!(option_value("n_gpu_layers").as_deref(), Some("99"));
        assert!(option_value("alias").unwrap().contains("ext-temp"), "{:?}", option_value("alias"));
        let extra = app.get_extra_args();
        assert_eq!(extra.row_count(), 1);
        assert_eq!(extra.row_data(0).unwrap().value, "--verbose");
        assert!(app.get_command_preview().contains("--alias ext-temp"), "preview: {}", app.get_command_preview());
    }
    save_png(&ui, "22_d3_register_prefilled.png");
    // Still nothing written before saving.
    assert!(!lab.join("profiles/ext-temp.json").exists());

    click(&ui, "Save Profile");
    {
        let app = h.app();
        let saved_path = lab.join("profiles/ext-temp.json");
        assert!(saved_path.is_file(), "Register + Save writes profiles/<id>.json");
        let on_disk: serde_json::Value = serde_json::from_str(&fs::read_to_string(&saved_path).unwrap()).unwrap();
        assert_eq!(on_disk["id"], "ext-temp");
        assert_eq!(on_disk["name"], "ext-temp");
        assert_eq!(on_disk["backend"], "lab-llama-cpp");
        assert_eq!(on_disk["model"], model_canonical.as_str());
        assert_eq!(on_disk["host"], "127.0.0.1");
        assert_eq!(on_disk["port"], serde_json::json!(port2));
        assert_eq!(on_disk["options"]["alias"], "ext-temp");
        assert_eq!(on_disk["options"]["ctx_size"], 4096);
        assert_eq!(on_disk["options"]["n_gpu_layers"], 99);
        assert_eq!(on_disk["options"]["parallel"], 1);
        assert_eq!(on_disk["options"]["jinja"], false);
        assert_eq!(on_disk["extra_args"], serde_json::json!(["--verbose"]));

        // The temporary row became the saved running profile (same PID, not restarted).
        assert_eq!(app.get_profiles().row_count(), 3, "saved qwen + conflict + registered ext-temp; no temp row");
        assert!(temp_row_for_pid(&app, temp2_pid).is_none(), "temporary profile must be gone after registration");
        let row = profile_row_by_id(&app, "ext-temp").expect("saved running profile");
        assert!(!row.temporary);
        assert_eq!(row.status, "running");
        assert!(row.runtime.starts_with(&format!("PID {temp2_pid} · up ")), "row runtime: {}", row.runtime);
        assert!(!row.conflict && !profile_row_by_id(&app, "conflict-saved").unwrap().conflict, "conflict clears once registered");
        assert_eq!(app.get_draft_id(), "ext-temp");
        assert!(!app.get_draft_dirty());
        assert_eq!(app.get_runtime_state(), "running");
        assert_eq!(runtime_pid(&app), Some(temp2_pid));
        assert!(!app.get_temp_open());
    }
    assert!(pid_alive(temp2_pid), "registering must not disturb the running process");
    save_png(&ui, "23_d3_registered_running.png");

    // Stop the registered (adopted) saved profile from the runtime bar.
    click(&ui, "Stop");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "stopped"),
        "registered adopted profile did not stop: {:?} ({})",
        h.app().get_runtime_state(),
        h.app().get_runtime_error()
    );
    assert!(externals.last_mut().unwrap().wait_gone(std::time::Duration::from_secs(5)), "adopted process Stop must terminate the external process");
    assert!(wait_port_released(port2, std::time::Duration::from_secs(5)), "port {port2} should be released");
    externals.clear();
    // Conflict gone: temp gone, saved profile stopped; no row flagged.
    click(&ui, "Refresh");
    {
        let app = h.app();
        let rows = app.get_profiles();
        assert!((0..rows.row_count()).filter_map(|i| rows.row_data(i)).all(|r| !r.conflict && !r.temporary));
    }

    // ============ C. Temporary profile Stop ============
    let port3 = loop { let p = free_loopback_port(); if p != port1 && p != port2 { break p; } };
    let args3 = fake_args(&model_path, "127.0.0.1", port3, "ext-stop", 2048, &[]);
    let temp3 = ExternalProcess::spawn(&exe, &args3, &bin);
    let temp3_pid = temp3.pid;
    assert!(wait_http_health(port3, std::time::Duration::from_secs(5)));
    externals.push(temp3);
    click(&ui, "Refresh");
    assert!(temp_row_for_pid(&h.app(), temp3_pid).is_some(), "temp row for ext-stop");
    click_nth(&ui, "ext-stop", 0);
    assert!(h.app().get_temp_open());
    assert_eq!(h.app().get_temp_name(), "ext-stop");
    click(&ui, "Stop");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || temp_row_for_pid(&h.app(), temp3_pid).is_none()),
        "stopped temporary profile should disappear: {:?}",
        temp_row_for_pid(&h.app(), temp3_pid)
    );
    assert!(externals.last_mut().unwrap().wait_gone(std::time::Duration::from_secs(5)), "Stop on a temporary profile must terminate the external process");
    assert!(!h.app().get_temp_open(), "temporary detail closes when the profile disappears");
    assert_eq!(h.app().get_profiles().row_count(), 3, "only the saved profiles remain");
    assert_eq!(fs::read_dir(lab.join("profiles")).unwrap().count(), 3);
    externals.clear();

    // ============ D. Unparseable command line → temporary with raw command, Stop only ============
    let port4 = loop { let p = free_loopback_port(); if ![port1, port2, port3].contains(&p) { break p; } };
    let raw_args: Vec<String> = vec!["--port".into(), port4.to_string(), "--host".into(), "127.0.0.1".into()];
    let bad = ExternalProcess::spawn(&exe, &raw_args, &bin);
    let bad_pid = bad.pid;
    assert!(wait_http_health(port4, std::time::Duration::from_secs(5)), "fake server runs even without -m");
    externals.push(bad);
    click(&ui, "Refresh");
    {
        let app = h.app();
        let row = temp_row_for_pid(&app, bad_pid).expect("unparseable backend process still appears as temporary");
        assert!(row.temporary);
        assert_eq!(row.status, "running");
        assert!(row.subtitle.contains("raw command"), "subtitle: {}", row.subtitle);
    }
    click_nth(&ui, &format!("llama-server (PID {bad_pid})"), 0);
    {
        let app = h.app();
        assert!(app.get_temp_open());
        assert!(app.get_temp_parse_error().contains("model"), "parse error: {}", app.get_temp_parse_error());
        assert!(app.get_temp_command().contains(&format!("--port {port4}")), "raw command: {}", app.get_temp_command());
        assert!(!app.get_can_temp_register(), "unparseable processes can only be stopped");
        assert!(app.get_can_temp_stop());
        assert!(app.get_temp_note().contains("only Stop"), "note: {}", app.get_temp_note());
        assert_eq!(app.get_temp_address(), format!("127.0.0.1:{port4}"), "address is sniffed best-effort");
    }
    save_png(&ui, "24_d3_unparseable_temp.png");
    click(&ui, "Stop");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || temp_row_for_pid(&h.app(), bad_pid).is_none()),
        "unparseable temporary profile should disappear after Stop"
    );
    assert!(externals.last_mut().unwrap().wait_gone(std::time::Duration::from_secs(5)));
    assert_eq!(fs::read_dir(lab.join("profiles")).unwrap().count(), 3, "still no temporary file written");
    externals.clear();

    // ============ E. Start of a saved profile blocked by an externally started process ============
    let port5 = loop { let p = free_loopback_port(); if ![port1, port2, port3, port4].contains(&p) { break p; } };
    let args5 = fake_args(&model_path, "127.0.0.1", port5, "ext-block", 2048, &[]);
    let blocker = ExternalProcess::spawn(&exe, &args5, &bin);
    let blocker_pid = blocker.pid;
    assert!(wait_http_health(port5, std::time::Duration::from_secs(5)));
    externals.push(blocker);
    // Saved profile on the same address (different options → stays stopped, conflicts with the temp).
    write_profile("blocked", "Blocked Profile", "127.0.0.1", port5, "blocked", 512, vec![]);
    click(&ui, "Refresh");
    {
        let app = h.app();
        let blocked = profile_row_by_id(&app, "blocked").unwrap();
        assert!(blocked.conflict && blocked.status == "stopped");
        let temp_row = temp_row_for_pid(&app, blocker_pid).unwrap();
        assert!(temp_row.conflict && temp_row.temporary);
    }
    click_nth(&ui, "Blocked Profile", 0);
    assert_eq!(h.app().get_runtime_state(), "stopped");
    click(&ui, "Start");
    {
        let app = h.app();
        assert!(app.get_port_conflict_open(), "Start must be blocked with the port-conflict dialog");
        assert_eq!(app.get_port_conflict_address(), format!("127.0.0.1:{port5}"));
        let occupier = app.get_port_conflict_occupier().to_string();
        assert!(occupier.contains("temporary profile"), "occupier should name the temporary profile: {occupier}");
        assert!(occupier.contains("ext-block"), "{occupier}");
        assert!(occupier.contains(&format!("PID {blocker_pid}")), "{occupier}");
        assert!(occupier.contains("running"), "{occupier}");
        assert_eq!(app.get_runtime_state(), "stopped", "nothing was started");
    }
    save_png(&ui, "25_d3_port_conflict_temp.png");
    let blocked_before = fs::read_to_string(lab.join("profiles/blocked.json")).unwrap();
    click(&ui, "Cancel");
    assert!(!h.app().get_port_conflict_open());
    assert_eq!(fs::read_to_string(lab.join("profiles/blocked.json")).unwrap(), blocked_before, "cancel changes nothing");
    assert_eq!(h.app().get_runtime_state(), "stopped");

    // Confirm: the saved profile port is updated, saved, and the profile starts on a free port.
    click(&ui, "Start");
    assert!(h.app().get_port_conflict_open());
    let label = h.app().get_port_conflict_label().to_string();
    let proposed: u16 = label.trim_start_matches("Use Port ").split_whitespace().next().unwrap().parse().expect("proposed port");
    assert_ne!(proposed, port5);
    assert_ne!(proposed, port1);
    click(&ui, &label);
    let on_disk: serde_json::Value = serde_json::from_str(&fs::read_to_string(lab.join("profiles/blocked.json")).unwrap()).unwrap();
    assert_eq!(on_disk["port"], serde_json::json!(proposed), "new port persisted");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "running"),
        "blocked profile did not start after confirming the new port: {:?} ({})",
        h.app().get_runtime_state(),
        h.app().get_runtime_error()
    );
    let blocked_pid = runtime_pid(&h.app()).unwrap();
    guard.track(blocked_pid);
    assert_ne!(blocked_pid, blocker_pid);
    {
        let app = h.app();
        let blocked = profile_row_by_id(&app, "blocked").unwrap();
        assert_eq!(blocked.status, "running");
        assert!(!blocked.conflict, "running on another port: conflict cleared");
        // After confirming, `blocked` runs on `proposed`; no stopped saved profile uses
        // `port5` anymore, so the temporary row is no longer flagged either.
        let temp_row = temp_row_for_pid(&app, blocker_pid).unwrap();
        assert!(!temp_row.conflict, "conflict clears when the saved profile moves to another port: {}", temp_row.conflict_text);
        assert!(temp_row.temporary);
    }
    // Stop the started profile, then the temporary one.
    click(&ui, "Stop");
    assert!(pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "stopped"));
    assert!(wait_pid_gone(blocked_pid, std::time::Duration::from_secs(3)));
    guard.pids.clear();
    click_nth(&ui, "ext-block", 0);
    assert!(h.app().get_temp_open());
    click(&ui, "Stop");
    assert!(pump_until(std::time::Duration::from_secs(10), || temp_row_for_pid(&h.app(), blocker_pid).is_none()));
    assert!(externals.last_mut().unwrap().wait_gone(std::time::Duration::from_secs(5)));
    assert!(wait_port_released(port5, std::time::Duration::from_secs(5)));
    externals.clear();
    // Remove the "blocked" profile to keep the restart-app assertions simple.
    fs::remove_file(lab.join("profiles/blocked.json")).unwrap();
    click(&ui, "Refresh");
    assert_eq!(h.app().get_profiles().row_count(), 3);

    // ============ F. Restart-app discovery: a new app instance adopts a still-running process ============
    let port6 = loop { let p = free_loopback_port(); if ![port1, port2, port3, port4, port5, proposed].contains(&p) { break p; } };
    let args6 = fake_args(&model_path, "127.0.0.1", port6, "ext-restart", 2048, &[]);
    let survivor = ExternalProcess::spawn(&exe, &args6, &bin);
    let survivor_pid = survivor.pid;
    assert!(wait_http_health(port6, std::time::Duration::from_secs(5)));
    externals.push(survivor);
    // Drop the first app instance (its timers/callbacks keep running in-process in this
    // headless test, but a brand-new controller/window is created next, like an app restart).
    drop(h);
    let h2 = Harness::start(&config_dir, None);
    let ui2 = Rc::clone(&h2.ui);
    {
        let app = h2.app();
        assert!(!app.get_show_chooser(), "saved workspace is opened automatically on restart");
        let temp_row = temp_row_for_pid(&app, survivor_pid).expect("startup discovery finds the process running before the restart");
        assert!(temp_row.temporary);
        assert_eq!(temp_row.status, "running");
        assert_eq!(temp_row.name, "ext-restart");
        assert!(temp_row.runtime.starts_with(&format!("PID {survivor_pid} · up ")), "row runtime: {}", temp_row.runtime);
        assert_eq!(app.get_profiles().row_count(), 4, "3 saved + 1 temporary");
    }
    save_png(&ui2, "26_d3_restart_app_temp.png");
    click_nth(&ui2, "ext-restart", 0);
    assert!(h2.app().get_temp_open());
    assert_eq!(h2.app().get_temp_pid(), survivor_pid.to_string());
    click(&ui2, "Stop");
    assert!(pump_until(std::time::Duration::from_secs(10), || temp_row_for_pid(&h2.app(), survivor_pid).is_none()));
    assert!(externals.last_mut().unwrap().wait_gone(std::time::Duration::from_secs(5)));
    assert!(wait_port_released(port6, std::time::Duration::from_secs(5)));
    externals.clear();
}

// =======================================================================================
// D4 — system prompt library + chat window (headless Slint UI end-to-end)
// =======================================================================================

fn chat_find(ui: &crate::ChatWindow, role: AccessibleRole, label: &str) -> Option<testing::ElementHandle> {
    testing::ElementQuery::from_root(ui)
        .match_accessible_role(role)
        .match_accessible_label(label)
        .find_first()
}

fn chat_find_any(ui: &crate::ChatWindow, label: &str) -> Option<testing::ElementHandle> {
    testing::ElementQuery::from_root(ui)
        .match_accessible_label(label)
        .find_first()
}

fn chat_scroll_view(ui: &crate::ChatWindow, view_id: &str, delta_y: f32) -> bool {
    let needle = view_id.to_string();
    let Some(view) = testing::ElementQuery::from_root(ui)
        .match_predicate(move |e| e.id().is_some_and(|id| id.contains(&needle)))
        .find_first()
    else {
        return false;
    };
    view.scroll(0.0, delta_y);
    testing::mock_elapsed_time(std::time::Duration::from_millis(80));
    true
}

/// Scrolls the chat sidebar until `pred` finds the wanted element.
fn chat_reveal(ui: &crate::ChatWindow, pred: impl Fn() -> bool) -> bool {
    if pred() {
        return true;
    }
    for dir in [-160.0f32, 160.0] {
        for _ in 0..30 {
            if pred() {
                return true;
            }
            if !chat_scroll_view(ui, "sidebar-scroll", dir) {
                return pred();
            }
        }
    }
    pred()
}

fn chat_click(ui: &crate::ChatWindow, label: &str) {
    let finder = || {
        chat_find(ui, AccessibleRole::Button, label)
            .or_else(|| chat_find(ui, AccessibleRole::Checkbox, label))
            .or_else(|| chat_find_any(ui, label))
    };
    if finder().is_none() {
        let _ = chat_reveal(ui, || finder().is_some());
    }
    let handle = finder().unwrap_or_else(|| {
        let all: Vec<String> = testing::ElementQuery::from_root(ui)
            .find_all()
            .into_iter()
            .filter_map(|h| h.accessible_label().map(|l| format!("{:?}:{}", h.accessible_role(), l)))
            .collect();
        panic!("chat window: no clickable element with accessible label {label:?}; all: {all:?}");
    });
    handle.mock_single_click(PointerEventButton::Left);
    testing::mock_elapsed_time(std::time::Duration::from_millis(20));
}

fn chat_type(ui: &crate::ChatWindow, label: &str, text: &str) {
    let finder = || chat_find(ui, AccessibleRole::TextInput, label);
    if finder().is_none() {
        let _ = chat_reveal(ui, || finder().is_some());
    }
    let handle = finder().unwrap_or_else(|| {
        let labels: Vec<String> = testing::ElementQuery::from_root(ui)
            .match_accessible_role(AccessibleRole::TextInput)
            .find_all()
            .into_iter()
            .filter_map(|h| h.accessible_label().map(|l| l.to_string()))
            .collect();
        panic!("chat window: no text input with accessible label {label:?}; visible: {labels:?}");
    });
    handle.set_accessible_value(text);
    testing::mock_elapsed_time(std::time::Duration::from_millis(20));
}

/// Advances mock time in small steps (so the 40 ms chat timer fires) and waits real time for
/// the reader thread, until `cond` holds.
fn chat_pump_until(timeout: std::time::Duration, mut cond: impl FnMut() -> bool) -> bool {
    let start = std::time::Instant::now();
    loop {
        testing::mock_elapsed_time(std::time::Duration::from_millis(50));
        if cond() {
            return true;
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(12));
    }
}

fn prompt_rows_of(app: &App<'_>) -> Vec<crate::PromptRow> {
    let rows = app.get_prompt_rows();
    (0..rows.row_count()).filter_map(|i| rows.row_data(i)).collect()
}

fn chat_prompt_rows_of(app: &App<'_>) -> Vec<crate::PromptRow> {
    let rows = app.get_chat_prompt_rows();
    (0..rows.row_count()).filter_map(|i| rows.row_data(i)).collect()
}

fn bubble_rows(app: &App<'_>) -> Vec<crate::ChatBubble> {
    let rows = app.get_chat_messages();
    (0..rows.row_count()).filter_map(|i| rows.row_data(i)).collect()
}

fn string_list(model: &slint::ModelRc<slint::SharedString>) -> Vec<String> {
    (0..model.row_count()).filter_map(|i| model.row_data(i)).map(|s| s.to_string()).collect()
}

fn read_json_lines(path: &Path) -> Vec<serde_json::Value> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("request log line is JSON"))
        .collect()
}

#[test]
fn ui_chat_and_system_prompt_library_flow() {
    if !cfg!(unix) {
        return;
    }
    if fake_llama_server_binary().is_none() {
        eprintln!("skipping D4 UI test: target/debug/fake-llama-server not built (run `cargo test --workspace`)");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let lab = tmp.path().join("lab");
    let bin = lab.join("llama.cpp/bin");
    assert!(install_fake_llama(&bin), "fixture binary must be available");
    let exe = bin.join(LlamaCppAdapter::executable_file_name());
    fs::create_dir_all(lab.join("models")).unwrap();
    let model_path = lab.join("models/qwen-d4.gguf");
    fs::write(&model_path, vec![7u8; 4096]).unwrap();
    fs::create_dir_all(lab.join("backends")).unwrap();
    fs::create_dir_all(lab.join("profiles")).unwrap();
    fs::create_dir_all(lab.join("system-prompts")).unwrap();
    fs::write(
        lab.join("backends/lab-llama-cpp.json"),
        serde_json::json!({
            "schema_version": 1, "id": "lab-llama-cpp", "name": "Lab llama.cpp",
            "adapter": ADAPTER_ID, "directory": bin.to_string_lossy()
        })
        .to_string(),
    )
    .unwrap();
    let port = free_loopback_port();
    let profile_path = lab.join("profiles/qwen-d4.json");
    fs::write(
        &profile_path,
        serde_json::json!({
            "schema_version": 1, "id": "qwen-d4", "name": "Qwen D4 Chat",
            "backend": "lab-llama-cpp", "model": model_path.to_string_lossy(),
            "host": "127.0.0.1", "port": port,
            "options": { "alias": "qwen-d4", "ctx_size": 2048, "temperature": 0.3, "top_k": 12 },
            "extra_args": []
        })
        .to_string(),
    )
    .unwrap();
    let profile_before = fs::read_to_string(&profile_path).unwrap();

    let prompt_json = |id: &str, name: &str, tags: &[&str], text: &str| {
        serde_json::json!({
            "schema_version": 1, "id": id, "name": name, "tags": tags, "text": text
        })
        .to_string()
    };
    let strict_file = lab.join("system-prompts/strict-code-reviewer.json");
    fs::write(
        &strict_file,
        prompt_json(
            "strict-code-reviewer",
            "Strict Code Reviewer",
            &["coding", "review", "english"],
            "You are a strict senior code reviewer.",
        ),
    )
    .unwrap();
    let strict_before = fs::read_to_string(&strict_file).unwrap();
    fs::write(
        lab.join("system-prompts/brief-answer.json"),
        prompt_json("brief-answer", "Brief Answer", &["writing", "english"], "Answer in one sentence."),
    )
    .unwrap();
    fs::write(
        lab.join("system-prompts/sql-helper.json"),
        prompt_json("sql-helper", "SQL Helper", &["coding", "sql"], "Write PostgreSQL queries only."),
    )
    .unwrap();

    let req_log = tmp.path().join("requests.jsonl");
    let config_dir = tmp.path().join("config");
    let mut guard = PidGuard::new();
    let mut externals: Vec<ExternalProcess> = Vec::new();

    // Fake server behavior for the first session: timings on, 15 ms between tokens.
    let env_delay = EnvGuard::set("FAKE_LLAMA_DELAY_MS", "15");
    let env_log = EnvGuard::set("FAKE_LLAMA_REQUEST_LOG", &req_log);
    let env_timings = EnvGuard::unset("FAKE_LLAMA_TIMINGS");
    let env_tokens = EnvGuard::unset("FAKE_LLAMA_TOKENS");
    let env_echo = EnvGuard::unset("FAKE_LLAMA_ECHO_PARAMS");
    let env_error = EnvGuard::unset("FAKE_LLAMA_ERROR");

    let h = Harness::start(&config_dir, Some(&lab));
    let ui = Rc::clone(&h.ui);
    click(&ui, "Use This Workspace");
    assert!(!h.app().get_show_chooser());

    // ============ A. System prompt library: list, search, tag filter, CRUD ============
    {
        let app = h.app();
        let names: Vec<String> = prompt_rows_of(&app).into_iter().map(|r| r.name.to_string()).collect();
        assert_eq!(names, vec!["Brief Answer", "SQL Helper", "Strict Code Reviewer"]);
        assert_eq!(string_list(&app.get_prompt_tags()), vec!["coding", "english", "review", "sql", "writing"]);
        let strict = prompt_rows_of(&app).into_iter().find(|r| r.id == "strict-code-reviewer").unwrap();
        assert_eq!(strict.tags, "coding, review, english");
        assert!(strict.preview.contains("strict senior code reviewer"));
        assert_eq!(strict.text, "You are a strict senior code reviewer.");
    }
    click(&ui, "Settings");
    assert!(h.app().get_settings_open());
    // Text search.
    type_into(&ui, "Search system prompts", "sql");
    {
        let names: Vec<String> = prompt_rows_of(&h.app()).into_iter().map(|r| r.name.to_string()).collect();
        assert_eq!(names, vec!["SQL Helper"], "text search filters by name/text/tags");
    }
    type_into(&ui, "Search system prompts", "strict senior");
    {
        let names: Vec<String> = prompt_rows_of(&h.app()).into_iter().map(|r| r.name.to_string()).collect();
        assert_eq!(names, vec!["Strict Code Reviewer"], "text search also matches the prompt text");
    }
    type_into(&ui, "Search system prompts", "");
    // Tag filter chips.
    click(&ui, "Settings filter tag coding");
    {
        let names: Vec<String> = prompt_rows_of(&h.app()).into_iter().map(|r| r.name.to_string()).collect();
        assert_eq!(names, vec!["SQL Helper", "Strict Code Reviewer"]);
        assert_eq!(h.app().get_prompt_tag_filter(), "coding");
    }
    click(&ui, "Settings filter tag all");
    assert_eq!(prompt_rows_of(&h.app()).len(), 3);
    assert_eq!(h.app().get_prompt_tag_filter(), "");

    // Add: validation errors keep the dialog open and write nothing.
    click(&ui, "Add System Prompt");
    {
        let app = h.app();
        assert!(app.get_prompt_editor_open());
        assert!(app.get_prompt_editor_is_new());
        assert_eq!(app.get_prompt_name(), "");
        assert_eq!(app.get_prompt_tags_text(), "");
        assert_eq!(app.get_prompt_text(), "");
    }
    click(&ui, "Save System Prompt");
    {
        let app = h.app();
        assert!(app.get_prompt_editor_open(), "dialog stays open on validation errors");
        let error = app.get_prompt_editor_error().to_string();
        assert!(error.contains("Name is required."), "{error}");
        assert!(error.contains("Text is required."), "{error}");
    }
    assert!(!lab.join("system-prompts/item.json").exists());

    type_into(&ui, "Prompt name", "Pirate");
    assert!(h.app().get_prompt_editor_id_hint().contains("pirate"), "{}", h.app().get_prompt_editor_id_hint());
    type_into(&ui, "Prompt tags", "fun, coding, fun");
    type_into(&ui, "Prompt text", "Talk like a pirate.");
    click(&ui, "Save System Prompt");
    {
        let app = h.app();
        assert!(!app.get_prompt_editor_open(), "error: {}", app.get_prompt_editor_error());
        assert_eq!(app.get_prompt_editor_error(), "");
        let names: Vec<String> = prompt_rows_of(&app).into_iter().map(|r| r.name.to_string()).collect();
        assert_eq!(names, vec!["Brief Answer", "Pirate", "SQL Helper", "Strict Code Reviewer"]);
        assert_eq!(string_list(&app.get_prompt_tags()), vec!["coding", "english", "fun", "review", "sql", "writing"]);
    }
    let pirate_file = lab.join("system-prompts/pirate.json");
    assert!(pirate_file.is_file(), "id slug matches the file name system-prompts/pirate.json");
    {
        let on_disk: serde_json::Value = serde_json::from_str(&fs::read_to_string(&pirate_file).unwrap()).unwrap();
        assert_eq!(on_disk["schema_version"], 1);
        assert_eq!(on_disk["id"], "pirate");
        assert_eq!(on_disk["name"], "Pirate");
        assert_eq!(on_disk["tags"], serde_json::json!(["fun", "coding"]), "tags trimmed + deduplicated");
        assert_eq!(on_disk["text"], "Talk like a pirate.");
        let files: Vec<String> = fs::read_dir(lab.join("system-prompts"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(!files.iter().any(|f| f.starts_with('.') || f.ends_with(".tmp")), "atomic writes leave no temp files: {files:?}");
    }
    save_png(&ui, "30_d4_settings_prompts.png");

    // Edit: id/file name stay stable, text updated.
    click(&ui, "Edit prompt Pirate");
    {
        let app = h.app();
        assert!(app.get_prompt_editor_open());
        assert!(!app.get_prompt_editor_is_new());
        assert_eq!(app.get_prompt_name(), "Pirate");
        assert_eq!(app.get_prompt_tags_text(), "fun, coding");
        assert_eq!(app.get_prompt_text(), "Talk like a pirate.");
        assert!(app.get_prompt_editor_id_hint().contains("system-prompts/pirate.json"));
    }
    type_into(&ui, "Prompt tags", "fun, coding, english");
    type_into(&ui, "Prompt text", "Talk like a friendly pirate.");
    click(&ui, "Save System Prompt");
    assert!(!h.app().get_prompt_editor_open());
    {
        let on_disk: serde_json::Value = serde_json::from_str(&fs::read_to_string(&pirate_file).unwrap()).unwrap();
        assert_eq!(on_disk["id"], "pirate");
        assert_eq!(on_disk["tags"], serde_json::json!(["fun", "coding", "english"]));
        assert_eq!(on_disk["text"], "Talk like a friendly pirate.");
    }

    // Delete: confirm dialog, cancel keeps the file, confirm removes it.
    click(&ui, "Delete prompt SQL Helper");
    {
        let app = h.app();
        assert!(app.get_confirm_open());
        assert_eq!(app.get_confirm_label(), "Delete Prompt");
        assert!(app.get_confirm_message().contains("system-prompts/sql-helper.json"), "{}", app.get_confirm_message());
    }
    click(&ui, "Cancel");
    assert!(!h.app().get_confirm_open());
    assert!(lab.join("system-prompts/sql-helper.json").exists());
    click(&ui, "Delete prompt SQL Helper");
    click(&ui, "Delete Prompt");
    assert!(!h.app().get_confirm_open());
    assert!(!lab.join("system-prompts/sql-helper.json").exists(), "system-prompts/sql-helper.json removed");
    {
        let app = h.app();
        let names: Vec<String> = prompt_rows_of(&app).into_iter().map(|r| r.name.to_string()).collect();
        assert_eq!(names, vec!["Brief Answer", "Pirate", "Strict Code Reviewer"]);
        assert_eq!(string_list(&app.get_prompt_tags()), vec!["coding", "english", "fun", "review", "writing"]);
    }
    // A tag filter that disappears is reset to all tags.
    click(&ui, "Settings filter tag fun");
    assert_eq!(prompt_rows_of(&h.app()).len(), 1);
    click(&ui, "Edit prompt Pirate");
    type_into(&ui, "Prompt tags", "coding");
    click(&ui, "Save System Prompt");
    assert_eq!(h.app().get_prompt_tag_filter(), "");
    assert_eq!(prompt_rows_of(&h.app()).len(), 3);
    click(&ui, "Close");
    assert!(!h.app().get_settings_open());

    // External file + watcher/refresh integration (valid file picked up, invalid reported non-fatally).
    fs::write(
        lab.join("system-prompts/watcher-prompt.json"),
        prompt_json("watcher-prompt", "Watcher Prompt", &["ops"], "Added on disk by another tool."),
    )
    .unwrap();
    click(&ui, "Refresh");
    {
        let app = h.app();
        assert_eq!(app.get_issues().row_count(), 0);
        let rows = prompt_rows_of(&app);
        assert_eq!(rows.len(), 4, "externally written system prompt picked up on Refresh");
        assert!(rows.iter().any(|r| r.name == "Watcher Prompt"));
    }
    fs::write(lab.join("system-prompts/broken.json"), "{ not json").unwrap();
    click(&ui, "Refresh");
    {
        let app = h.app();
        assert!(app.get_issues().row_count() >= 1, "invalid prompt file reported as a config issue");
        let issues: Vec<String> = (0..app.get_issues().row_count())
            .filter_map(|i| app.get_issues().row_data(i))
            .map(|r| r.text.to_string())
            .collect();
        assert!(issues.iter().any(|t| t.contains("system-prompts/broken.json") && t.contains("invalid JSON")), "{issues:?}");
        assert_eq!(prompt_rows_of(&app).len(), 4, "valid prompts still load while another file is invalid");
    }
    fs::remove_file(lab.join("system-prompts/broken.json")).unwrap();
    click(&ui, "Refresh");
    assert_eq!(h.app().get_issues().row_count(), 0);
    assert_eq!(prompt_rows_of(&h.app()).len(), 4);
    save_png(&ui, "31_d4_settings_prompts_after_crud.png");

    // ============ B. Chat button gating + opening the separate window ============
    click_nth(&ui, "Qwen D4 Chat", 0);
    assert!(h.app().get_editor_open());
    assert!(!h.app().get_can_chat(), "Chat is disabled while the profile is stopped");
    click(&ui, "Start");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "running"),
        "fake llama-server did not start: {:?} ({})",
        h.app().get_runtime_state(),
        h.app().get_runtime_error()
    );
    let pid1 = runtime_pid(&h.app()).unwrap();
    guard.track(pid1);
    assert!(h.app().get_can_chat(), "Chat is enabled on a running profile whose adapter supports chat");
    save_png(&ui, "32_d4_chat_button_running.png");

    click(&ui, "Chat");
    let chat_win = h
        .ctl
        .borrow()
        .chat_window_weak_for_test()
        .expect("chat window created")
        .upgrade()
        .expect("chat window alive");
    chat_win.window().set_size(slint::LogicalSize::new(1180.0, 860.0));
    testing::mock_elapsed_time(std::time::Duration::from_millis(80));
    {
        let app = h.app();
        assert_eq!(app.get_chat_profile_name(), "Qwen D4 Chat");
        assert_eq!(app.get_chat_profile_subtitle(), format!("127.0.0.1:{port}"));
        assert_eq!(app.get_chat_model_label(), "qwen-d4");
        assert!(app.get_chat_ready());
        assert!(app.get_chat_title().contains("Qwen D4 Chat"), "{}", app.get_chat_title());
        let sidebar = app.get_chat_sidebar_width();
        assert!((sidebar - 360.0).abs() < 0.5, "default sidebar width: {sidebar}");
        assert!(sidebar < 1180.0 - sidebar, "sidebar is narrower by default than the central chat");
        assert!(app.get_chat_messages().row_count() == 0, "a newly opened chat is empty");
        assert_eq!(app.get_chat_system_prompt(), "");
        assert_eq!(app.get_chat_imported_name(), "");
        assert_eq!(app.get_chat_error(), "");
        // Parameters initialized from the profile options (temperature 0.3, top_k 12) or the
        // adapter defaults; max_tokens has no adapter default and starts unset.
        assert_eq!(app.get_chat_param_temperature(), "0.3");
        assert_eq!(app.get_chat_param_top_p(), "0.95");
        assert_eq!(app.get_chat_param_top_k(), "12");
        assert_eq!(app.get_chat_param_min_p(), "0.05");
        assert_eq!(app.get_chat_param_repeat_penalty(), "1.0");
        assert_eq!(app.get_chat_param_max_tokens(), "");
        assert!(app.get_chat_params_defaults_note().contains("temperature 0.3"));
        assert!(app.get_chat_params_defaults_note().contains("max_tokens unset"));
        assert!(!app.get_chat_can_send());
    }

    // Splitter clamping (drag is wired to this same action).
    ui.global::<crate::Actions>().invoke_chat_sidebar_resized(430.0);
    assert!((h.app().get_chat_sidebar_width() - 430.0).abs() < 0.5);
    ui.global::<crate::Actions>().invoke_chat_sidebar_resized(9999.0);
    assert!((h.app().get_chat_sidebar_width() - 560.0).abs() < 0.5, "sidebar width clamped to the maximum");
    ui.global::<crate::Actions>().invoke_chat_sidebar_resized(5.0);
    assert!((h.app().get_chat_sidebar_width() - 260.0).abs() < 0.5, "sidebar width clamped to the minimum");
    ui.global::<crate::Actions>().invoke_chat_sidebar_resized(420.0);

    // ============ C. Import from the library with search + tag filter, edit on the fly ============
    {
        let app = h.app();
        assert_eq!(chat_prompt_rows_of(&app).len(), 4, "chat import list starts with the whole library");
        assert_eq!(string_list(&app.get_chat_tags()), vec!["coding", "english", "ops", "review", "writing"]);
    }
    chat_click(&chat_win, "Filter by tag coding");
    {
        let rows = chat_prompt_rows_of(&h.app());
        let names: Vec<String> = rows.iter().map(|r| r.name.to_string()).collect();
        assert_eq!(names, vec!["Pirate", "Strict Code Reviewer"], "tag filter narrows the import list");
    }
    chat_click(&chat_win, "Filter by tag ops");
    {
        let names: Vec<String> = chat_prompt_rows_of(&h.app()).into_iter().map(|r| r.name.to_string()).collect();
        assert_eq!(names, vec!["Watcher Prompt"]);
    }
    chat_click(&chat_win, "Filter by tag coding");
    chat_type(&chat_win, "Chat prompt search", "review");
    {
        let rows = chat_prompt_rows_of(&h.app());
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].name, "Strict Code Reviewer");
        assert_eq!(rows[0].text, "You are a strict senior code reviewer.");
    }
    save_window_png(&chat_win, "33_d4_chat_prompt_filter.png");
    chat_click(&chat_win, "Import prompt Strict Code Reviewer");
    {
        let app = h.app();
        assert_eq!(app.get_chat_system_prompt(), "You are a strict senior code reviewer.", "import copies the prompt text");
        assert_eq!(app.get_chat_imported_name(), "Strict Code Reviewer");
        assert_eq!(h.ctl.borrow().chat_prompt_text_for_test(), "You are a strict senior code reviewer.");
        assert_eq!(h.ctl.borrow().chat_imported_name_for_test(), "Strict Code Reviewer");
        assert_eq!(fs::read_to_string(&strict_file).unwrap(), strict_before, "importing never modifies the library");
        let rows = chat_prompt_rows_of(&app);
        assert!(rows.iter().any(|r| r.id == "strict-code-reviewer" && r.active), "imported prompt highlighted");
    }
    // Edit the imported prompt on the fly (session only, library and profile untouched).
    chat_type(&chat_win, "System prompt", "You are a strict reviewer. Reply in 3 words.");
    {
        let app = h.app();
        assert_eq!(app.get_chat_system_prompt(), "You are a strict reviewer. Reply in 3 words.");
        assert_eq!(h.ctl.borrow().chat_prompt_text_for_test(), "You are a strict reviewer. Reply in 3 words.");
        assert_eq!(fs::read_to_string(&strict_file).unwrap(), strict_before, "editing in chat never modifies the library");
    }

    // ============ D. Parameters: session overrides, validation, Reset defaults ============
    chat_type(&chat_win, "Parameter temperature", "0.5");
    chat_type(&chat_win, "Parameter top_k", "20");
    chat_type(&chat_win, "Parameter max_tokens", "24");
    // top_p / min_p / repeat_penalty stay at defaults (0.95, 0.05, 1.0) and are sent too.
    chat_type(&chat_win, "Parameter temperature", "abc");
    {
        let app = h.app();
        let error = app.get_chat_params_error().to_string();
        assert!(error.contains("Temperature") && error.contains("must be a number"), "{error}");
        assert!(!app.get_chat_can_send(), "invalid parameters disable Send");
    }
    chat_type(&chat_win, "Chat message", "Hello D4");
    assert!(!h.app().get_chat_can_send(), "Send stays disabled while a parameter is invalid");
    chat_type(&chat_win, "Parameter temperature", "0.5");
    assert_eq!(h.app().get_chat_params_error(), "");
    assert!(h.app().get_chat_can_send(), "Send is enabled once parameters and input are valid");

    // ============ E. Send: streaming SSE, bubbles, server timings speed ============
    chat_click(&chat_win, "Send");
    {
        let app = h.app();
        assert!(app.get_chat_streaming(), "response streams asynchronously");
        assert!(app.get_chat_messages().row_count() == 2, "user bubble + streaming assistant bubble");
        let bubbles = bubble_rows(&app);
        assert_eq!(bubbles[0].role, "user");
        assert_eq!(bubbles[0].text, "Hello D4");
        assert_eq!(bubbles[1].role, "assistant");
        assert_eq!(bubbles[1].meta_kind, "streaming");
        assert_eq!(app.get_chat_input(), "", "composer cleared after Send");
        assert!(chat_find(&chat_win, AccessibleRole::Button, "Stop generation").is_some(), "Stop generation is offered while streaming");
    }
    assert!(
        chat_pump_until(std::time::Duration::from_secs(15), || !h.app().get_chat_streaming()),
        "assistant response did not finish: {:?}",
        h.app().get_chat_error()
    );
    {
        let app = h.app();
        assert_eq!(app.get_chat_error(), "");
        let bubbles = bubble_rows(&app);
        assert_eq!(bubbles.len(), 2);
        let assistant = &bubbles[1];
        assert_eq!(assistant.role, "assistant");
        // Fake server tokens: "Fake" " reply" " to:" " Hello" " D4" + params echo + system echo.
        assert_eq!(
            assistant.text,
            "Fake reply to: Hello D4 [model=qwen-d4 temperature=0.5 top_p=0.95 top_k=20 min_p=0.05 repeat_penalty=1.0 max_tokens=24] [system=You are a strict reviewer. Reply in 3 words.]"
        );
        assert_eq!(assistant.meta_kind, "server", "llama.cpp timings are used when available: {}", assistant.meta);
        assert!(assistant.meta.contains("66.7 tok/s · server timings"), "meta: {}", assistant.meta);
        assert!(assistant.meta.contains("7 tokens"), "meta: {}", assistant.meta);
        assert!(assistant.meta.contains("TTFT "), "meta: {}", assistant.meta);
        assert!(!app.get_chat_can_send(), "empty composer cannot be sent");
    }
    // The request actually carried system prompt, edited parameters and profile model alias.
    {
        let log = read_json_lines(&req_log);
        assert_eq!(log.len(), 1);
        let body = &log[0];
        assert_eq!(body["model"], "qwen-d4", "model = profile alias");
        assert_eq!(body["stream"], true);
        assert_eq!(body["temperature"], 0.5);
        assert_eq!(body["top_p"], 0.95);
        assert_eq!(body["top_k"], 20);
        assert_eq!(body["min_p"], 0.05);
        assert_eq!(body["repeat_penalty"], 1.0);
        assert_eq!(body["max_tokens"], 24);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[0]["content"], "You are a strict reviewer. Reply in 3 words.");
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[1]["content"], "Hello D4");
    }
    save_window_png(&chat_win, "34_d4_chat_server_timings.png");

    // ============ F. Second turn: history + on-the-fly system prompt edit ============
    chat_type(&chat_win, "System prompt", "Be terse.");
    chat_type(&chat_win, "Chat message", "Second question");
    chat_click(&chat_win, "Send");
    assert!(chat_pump_until(std::time::Duration::from_secs(15), || !h.app().get_chat_streaming()));
    let first_reply_text = {
        let bubbles = bubble_rows(&h.app());
        assert_eq!(bubbles.len(), 4);
        assert_eq!(bubbles[2].role, "user");
        assert_eq!(bubbles[2].text, "Second question");
        assert_eq!(bubbles[3].role, "assistant");
        assert!(bubbles[3].text.contains("Fake reply to: Second question"), "{}", bubbles[3].text);
        assert!(bubbles[3].text.contains("[system=Be terse.]"), "the edited prompt applied to the next message: {}", bubbles[3].text);
        bubbles[1].text.to_string()
    };
    {
        let log = read_json_lines(&req_log);
        assert_eq!(log.len(), 2);
        let messages = log[1]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 4, "system + history + new user");
        assert_eq!(messages[0]["content"], "Be terse.");
        assert_eq!(messages[1]["content"], "Hello D4");
        assert_eq!(messages[2]["role"], "assistant");
        assert_eq!(messages[2]["content"], first_reply_text.as_str());
        assert_eq!(messages[3]["role"], "user");
        assert_eq!(messages[3]["content"], "Second question");
    }

    // Reset defaults restores profile/adapter defaults; the profile JSON was never written.
    chat_click(&chat_win, "Reset defaults");
    {
        let app = h.app();
        assert_eq!(app.get_chat_param_temperature(), "0.3");
        assert_eq!(app.get_chat_param_top_p(), "0.95");
        assert_eq!(app.get_chat_param_top_k(), "12");
        assert_eq!(app.get_chat_param_min_p(), "0.05");
        assert_eq!(app.get_chat_param_repeat_penalty(), "1.0");
        assert_eq!(app.get_chat_param_max_tokens(), "");
        assert_eq!(app.get_chat_params_error(), "");
    }
    // Send a third message after reset to verify defaults go into the request, not the overrides.
    chat_type(&chat_win, "Parameter temperature", "0.5");
    chat_click(&chat_win, "Reset defaults");
    chat_type(&chat_win, "Chat message", "Defaults now");
    chat_click(&chat_win, "Send");
    assert!(chat_pump_until(std::time::Duration::from_secs(15), || !h.app().get_chat_streaming()));
    {
        let log = read_json_lines(&req_log);
        assert_eq!(log.len(), 3);
        let body = &log[2];
        assert_eq!(body["temperature"], 0.3);
        assert_eq!(body["top_k"], 12);
        assert_eq!(body["max_tokens"], serde_json::Value::Null, "max_tokens omitted when unset");
        assert!(body.get("max_tokens").is_none());
    }
    assert_eq!(fs::read_to_string(&profile_path).unwrap(), profile_before, "chat parameters are never written back to the profile JSON");

    // ============ G. Closing the window clears the chat; reopening starts empty ============
    chat_click(&chat_win, "Close chat");
    {
        let app = h.app();
        assert_eq!(app.get_chat_profile_name(), "");
        assert_eq!(app.get_chat_messages().row_count(), 0);
        assert_eq!(app.get_chat_system_prompt(), "");
        assert_eq!(app.get_chat_imported_name(), "");
        assert!(!app.get_chat_ready());
        assert!(!app.get_chat_can_send());
        assert_eq!(h.ctl.borrow().chat_prompt_text_for_test(), "");
    }
    // Closing the chat must not stop the profile's process.
    assert!(pid_alive(pid1), "closing the chat must not stop the process");
    assert_eq!(h.app().get_runtime_state(), "running");
    click(&ui, "Stop");
    assert!(pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "stopped"));
    assert!(wait_pid_gone(pid1, std::time::Duration::from_secs(3)));
    guard.pids.clear();
    assert!(wait_port_released(port, std::time::Duration::from_secs(5)));

    // ============ H. Second session: estimated speed fallback, New chat, Stop generation ============
    drop(env_delay);
    drop(env_log);
    drop(env_timings);
    drop(env_tokens);
    drop(env_echo);
    drop(env_error);
    let req_log2 = tmp.path().join("requests2.jsonl");
    let env2_delay = EnvGuard::set("FAKE_LLAMA_DELAY_MS", "25");
    let env2_tokens = EnvGuard::set("FAKE_LLAMA_TOKENS", "40");
    let env2_timings = EnvGuard::set("FAKE_LLAMA_TIMINGS", "0");
    let env2_log = EnvGuard::set("FAKE_LLAMA_REQUEST_LOG", &req_log2);

    click(&ui, "Start");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "running"),
        "fake llama-server did not restart: {:?} ({})",
        h.app().get_runtime_state(),
        h.app().get_runtime_error()
    );
    let pid2 = runtime_pid(&h.app()).unwrap();
    guard.track(pid2);
    click(&ui, "Chat");
    testing::mock_elapsed_time(std::time::Duration::from_millis(50));
    {
        let app = h.app();
        assert_eq!(app.get_chat_messages().row_count(), 0, "reopening the chat shows an empty conversation");
        assert_eq!(app.get_chat_system_prompt(), "");
        assert_eq!(app.get_chat_imported_name(), "");
        assert_eq!(app.get_chat_param_temperature(), "0.3", "parameters are re-initialized from the profile on reopen");
        assert_eq!(app.get_chat_param_top_k(), "12");
        assert_eq!(app.get_chat_param_max_tokens(), "");
    }

    // Estimated speed: the fake server omits `timings`; the client computes tokens / decode time.
    chat_type(&chat_win, "Parameter max_tokens", "64");
    chat_type(&chat_win, "Chat message", "Estimate speed");
    chat_click(&chat_win, "Send");
    assert!(
        chat_pump_until(std::time::Duration::from_secs(20), || !h.app().get_chat_streaming()),
        "estimated-speed response did not finish: {:?}",
        h.app().get_chat_error()
    );
    {
        let app = h.app();
        assert_eq!(app.get_chat_error(), "");
        let bubbles = bubble_rows(&app);
        assert_eq!(bubbles.len(), 2);
        let assistant = &bubbles[1];
        assert!(assistant.text.contains("Fake reply to: Estimate speed"), "{}", assistant.text);
        assert!(assistant.text.contains(" tok33"), "40 tokens forced by the fixture: {}", assistant.text);
        assert_eq!(assistant.meta_kind, "estimated", "no server timings -> estimated: {}", assistant.meta);
        assert!(assistant.meta.contains("estimated (client-side)"), "meta: {}", assistant.meta);
        assert!(!assistant.meta.contains("server timings"), "meta: {}", assistant.meta);
        assert!(assistant.meta.contains("40 tokens"), "meta: {}", assistant.meta);
        let speed: f64 = assistant.meta.split_whitespace().next().unwrap().parse().expect("numeric speed");
        assert!(speed > 1.0 && speed < 1000.0, "estimated speed should be plausible: {speed}");
    }
    save_window_png(&chat_win, "35_d4_chat_estimated_speed.png");

    // New chat: clears the conversation, keeps the editable system prompt and parameters.
    chat_type(&chat_win, "System prompt", "Keep this.");
    chat_click(&chat_win, "New chat");
    {
        let app = h.app();
        assert_eq!(app.get_chat_messages().row_count(), 0, "New chat clears the conversation");
        assert_eq!(app.get_chat_system_prompt(), "Keep this.", "the system prompt is kept across New chat");
        assert_eq!(app.get_chat_param_temperature(), "0.3");
        assert_eq!(app.get_chat_param_max_tokens(), "64", "parameters are kept across New chat");
        assert!(!app.get_chat_can_send());
    }
    chat_type(&chat_win, "Chat message", "Fresh start");
    chat_click(&chat_win, "Send");
    assert!(chat_pump_until(std::time::Duration::from_secs(20), || !h.app().get_chat_streaming()));
    {
        let log = read_json_lines(&req_log2);
        assert_eq!(log.len(), 2, "Fresh start is the second request of this session");
        let messages = log[1]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2, "New chat dropped the previous history");
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[0]["content"], "Keep this.");
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[1]["content"], "Fresh start");
    }

    // Stop generation while streaming: partial text kept, marked stopped.
    chat_type(&chat_win, "Chat message", "Stop me please");
    chat_click(&chat_win, "Send");
    assert!(
        chat_pump_until(std::time::Duration::from_secs(5), || {
            let bubbles = bubble_rows(&h.app());
            // Wait for at least three streamed tokens so the partial response also has a
            // client-side speed estimate when stopped.
            bubbles.last().is_some_and(|b| b.role == "assistant" && b.text.contains(" to:"))
        }),
        "streaming did not produce partial text before stop"
    );
    {
        let bubbles = bubble_rows(&h.app());
        let last = bubbles.last().unwrap();
        assert_eq!(last.meta_kind, "streaming");
        assert!(!last.text.contains("tok30"), "still streaming before Stop: {}", last.text.len());
        assert!(h.app().get_chat_streaming());
    }
    chat_click(&chat_win, "Stop generation");
    assert!(
        chat_pump_until(std::time::Duration::from_secs(10), || !h.app().get_chat_streaming()),
        "Stop generation did not end the stream"
    );
    {
        let app = h.app();
        assert_eq!(app.get_chat_error(), "", "stopping is not an error");
        let bubbles = bubble_rows(&app);
        assert_eq!(bubbles.len(), 4, "Fresh start turn + stopped turn");
        assert_eq!(bubbles[2].text, "Stop me please");
        let assistant = &bubbles[3];
        assert!(!assistant.text.trim().is_empty(), "partial text is kept");
        assert!(!assistant.text.contains("tok30"), "generation stopped early: {}", assistant.text);
        assert!(assistant.meta.contains("stopped"), "meta: {}", assistant.meta);
        assert!(assistant.meta.contains("estimated (client-side)"), "meta: {}", assistant.meta);
        assert_eq!(assistant.meta_kind, "estimated");
        assert!(app.get_chat_ready());
        assert!(chat_find(&chat_win, AccessibleRole::Button, "Send").is_some(), "Send is back after stopping");
    }
    save_window_png(&chat_win, "36_d4_chat_stopped.png");

    // ============ I. Profile stops while the chat is open: input disabled + error ============
    let bubbles_before_stop = bubble_rows(&h.app()).len();
    click(&ui, "Stop");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || {
            h.app().get_runtime_state() == "stopped" && !h.app().get_chat_ready()
        }),
        "chat did not notice the profile stopping: chat_ready={} runtime={:?}",
        h.app().get_chat_ready(),
        h.app().get_runtime_state()
    );
    assert!(wait_pid_gone(pid2, std::time::Duration::from_secs(3)));
    guard.pids.clear();
    {
        let app = h.app();
        assert!(!app.get_chat_ready());
        assert!(!h.app().get_can_chat(), "Chat button disabled again once the profile stopped");
        assert!(app.get_chat_error().contains("stopped"), "error: {}", app.get_chat_error());
        assert!(app.get_chat_unavailable_note().contains("disabled"), "{}", app.get_chat_unavailable_note());
        assert_eq!(app.get_chat_status(), "Profile stopped");
        assert!(!app.get_chat_can_send());
        assert!(!app.get_chat_streaming());
        assert_eq!(bubble_rows(&app).len(), bubbles_before_stop, "the conversation stays visible");
    }
    chat_type(&chat_win, "Chat message", "after stop");
    assert!(!h.app().get_chat_can_send(), "input cannot be sent while the profile is stopped");
    save_window_png(&chat_win, "37_d4_chat_profile_stopped.png");

    // Closing the window with the OS close request clears the conversation.
    chat_win.window().dispatch_event(WindowEvent::CloseRequested);
    testing::mock_elapsed_time(std::time::Duration::from_millis(80));
    {
        let app = h.app();
        assert_eq!(app.get_chat_profile_name(), "", "OS close clears the chat target");
        assert_eq!(app.get_chat_messages().row_count(), 0, "OS close clears the conversation");
        assert_eq!(app.get_chat_system_prompt(), "");
        assert_eq!(app.get_chat_error(), "");
        assert!(!app.get_chat_ready());
        assert_eq!(h.ctl.borrow().chat_prompt_text_for_test(), "");
    }
    drop(env2_delay);
    drop(env2_tokens);
    drop(env2_timings);
    drop(env2_log);

    // ============ J. Chat on an adopted temporary profile ============
    let port2 = loop {
        let p = free_loopback_port();
        if p != port {
            break p;
        }
    };
    let req_log3 = tmp.path().join("requests3.jsonl");
    let env3_log = EnvGuard::set("FAKE_LLAMA_REQUEST_LOG", &req_log3);
    let args = fake_args(&model_path, "127.0.0.1", port2, "ext-chat", 4096, &["--verbose"]);
    let temp = ExternalProcess::spawn(&exe, &args, &bin);
    let temp_pid = temp.pid;
    assert!(wait_http_health(port2, std::time::Duration::from_secs(5)), "external temp server not ready");
    externals.push(temp);
    click(&ui, "Refresh");
    assert!(temp_row_for_pid(&h.app(), temp_pid).is_some(), "temp row for the ext-chat process");
    click_nth(&ui, "ext-chat", 0);
    {
        let app = h.app();
        assert!(app.get_temp_open());
        assert!(app.get_can_temp_chat(), "Chat enabled on a running temporary profile whose adapter supports chat");
    }
    save_png(&ui, "38_d4_temp_chat_button.png");
    click(&ui, "Chat");
    testing::mock_elapsed_time(std::time::Duration::from_millis(80));
    {
        let app = h.app();
        assert_eq!(app.get_chat_profile_name(), "ext-chat");
        assert_eq!(app.get_chat_profile_subtitle(), format!("127.0.0.1:{port2}"));
        assert_eq!(app.get_chat_model_label(), "ext-chat", "model = alias deduced from the running process");
        assert!(app.get_chat_ready());
        // Temporary profiles have no saved profile options: adapter defaults apply.
        assert_eq!(app.get_chat_param_temperature(), "0.8");
        assert_eq!(app.get_chat_param_top_p(), "0.95");
        assert_eq!(app.get_chat_param_top_k(), "40");
        assert_eq!(app.get_chat_param_min_p(), "0.05");
        assert_eq!(app.get_chat_param_repeat_penalty(), "1.0");
        assert_eq!(app.get_chat_param_max_tokens(), "");
        assert_eq!(app.get_chat_messages().row_count(), 0);
        assert_eq!(app.get_chat_system_prompt(), "");
    }
    chat_type(&chat_win, "Chat message", "Temp hello");
    chat_click(&chat_win, "Send");
    assert!(
        chat_pump_until(std::time::Duration::from_secs(15), || !h.app().get_chat_streaming()),
        "temp profile chat did not finish: {:?}",
        h.app().get_chat_error()
    );
    {
        let app = h.app();
        assert_eq!(app.get_chat_error(), "");
        let bubbles = bubble_rows(&app);
        assert_eq!(bubbles.len(), 2);
        assert_eq!(bubbles[0].text, "Temp hello");
        assert!(bubbles[1].text.contains("Fake reply to: Temp hello"), "{}", bubbles[1].text);
        assert!(bubbles[1].text.contains("model=ext-chat"), "{}", bubbles[1].text);
        assert_eq!(bubbles[1].meta_kind, "server");
        assert!(bubbles[1].meta.contains("server timings"), "{}", bubbles[1].meta);
        let log = read_json_lines(&req_log3);
        assert_eq!(log.len(), 1);
        assert_eq!(log[0]["model"], "ext-chat");
        let messages = log[0]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 1, "no system prompt was set");
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["content"], "Temp hello");
        assert_eq!(log[0]["temperature"], 0.8);
        assert_eq!(log[0]["max_tokens"], serde_json::Value::Null);
    }
    save_window_png(&chat_win, "39_d4_chat_temp_profile.png");

    // Closing the chat keeps the external process alive; the temporary profile stays running.
    chat_click(&chat_win, "Close chat");
    assert_eq!(h.app().get_chat_profile_name(), "");
    assert!(pid_alive(temp_pid), "closing the chat must not stop the adopted process");
    assert_eq!(temp_row_for_pid(&h.app(), temp_pid).unwrap().status, "running");
    click(&ui, "Stop");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || temp_row_for_pid(&h.app(), temp_pid).is_none()),
        "temporary profile did not stop"
    );
    assert!(externals.last_mut().unwrap().wait_gone(std::time::Duration::from_secs(5)));
    assert!(wait_port_released(port2, std::time::Duration::from_secs(5)));
    externals.clear();
    drop(env3_log);
    assert_eq!(fs::read_to_string(&profile_path).unwrap(), profile_before, "the saved profile JSON was never modified by chat");
}

// =======================================================================================
// Chat UX fixes: top bar/icon layout, separate collapsible thinking, Cmd/Ctrl+Enter,
// selectable bubble text (headless Slint UI end-to-end)
// =======================================================================================

fn chat_dispatch_key(ui: &crate::ChatWindow, text: &str) {
    let adapter = WindowInner::from_pub(ui.window()).window_adapter();
    let text = slint::SharedString::from(text);
    adapter.window().dispatch_event(WindowEvent::KeyPressed { text: text.clone() });
    adapter.window().dispatch_event(WindowEvent::KeyReleased { text });
    testing::mock_elapsed_time(std::time::Duration::from_millis(20));
}

/// Holds `modifier` down, presses/releases `key`, then releases the modifier (the same
/// events the windowing system sends). Slint maps Cmd on macOS to the `control` modifier
/// and Ctrl to `meta`; the chat shortcuts accept both.
fn chat_dispatch_with_modifier(ui: &crate::ChatWindow, modifier: slint::platform::Key, key: &str) {
    let adapter = WindowInner::from_pub(ui.window()).window_adapter();
    let modifier_text: slint::SharedString = modifier.into();
    let key_text = slint::SharedString::from(key);
    adapter.window().dispatch_event(WindowEvent::KeyPressed { text: modifier_text.clone() });
    adapter.window().dispatch_event(WindowEvent::KeyPressed { text: key_text.clone() });
    adapter.window().dispatch_event(WindowEvent::KeyReleased { text: key_text });
    adapter.window().dispatch_event(WindowEvent::KeyReleased { text: modifier_text });
    testing::mock_elapsed_time(std::time::Duration::from_millis(20));
}

fn chat_dispatch_modifier_enter(ui: &crate::ChatWindow, modifier: slint::platform::Key) {
    chat_dispatch_with_modifier(ui, modifier, "\n");
}

/// Clipboard contents set through the headless testing backend's in-memory clipboard.
fn chat_clipboard_text(ui: &crate::ChatWindow) -> Option<String> {
    WindowInner::from_pub(ui.window())
        .context()
        .platform()
        .clipboard_text(slint::platform::Clipboard::DefaultClipboard)
}

fn chat_focus_composer(ui: &crate::ChatWindow) {
    let composer = chat_find(ui, AccessibleRole::TextInput, "Chat message").expect("chat composer");
    composer.mock_single_click(PointerEventButton::Left);
    testing::mock_elapsed_time(std::time::Duration::from_millis(30));
}

#[test]
fn ui_chat_thinking_shortcut_and_selectable_text() {
    if !cfg!(unix) {
        return;
    }
    if fake_llama_server_binary().is_none() {
        eprintln!("skipping chat UX UI test: target/debug/fake-llama-server not built (run `cargo test --workspace`)");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let lab = tmp.path().join("lab");
    let bin = lab.join("llama.cpp/bin");
    assert!(install_fake_llama(&bin), "fixture binary must be available");
    fs::create_dir_all(lab.join("models")).unwrap();
    let model_path = lab.join("models/think.gguf");
    fs::write(&model_path, vec![5u8; 4096]).unwrap();
    fs::create_dir_all(lab.join("backends")).unwrap();
    fs::create_dir_all(lab.join("profiles")).unwrap();
    fs::create_dir_all(lab.join("system-prompts")).unwrap();
    fs::write(
        lab.join("backends/lab-llama-cpp.json"),
        serde_json::json!({
            "schema_version": 1, "id": "lab-llama-cpp", "name": "Lab llama.cpp",
            "adapter": ADAPTER_ID, "directory": bin.to_string_lossy()
        })
        .to_string(),
    )
    .unwrap();
    let port = free_loopback_port();
    let profile_path = lab.join("profiles/think.json");
    fs::write(
        &profile_path,
        serde_json::json!({
            "schema_version": 1, "id": "think", "name": "Think Chat",
            "backend": "lab-llama-cpp", "model": model_path.to_string_lossy(),
            "host": "127.0.0.1", "port": port,
            "options": { "alias": "think-model", "ctx_size": 2048, "temperature": 0.3 },
            "extra_args": []
        })
        .to_string(),
    )
    .unwrap();
    let profile_before = fs::read_to_string(&profile_path).unwrap();
    let req_log = tmp.path().join("requests.jsonl");
    let config_dir = tmp.path().join("config");
    let mut guard = PidGuard::new();

    // Start the harness first: it holds the process-wide ENV_LOCK for the whole test, so the
    // fake-server environment below is set and spawned without racing other UI tests.
    let h = Harness::start(&config_dir, Some(&lab));
    let env_delay = EnvGuard::set("FAKE_LLAMA_DELAY_MS", "40");
    let env_reasoning = EnvGuard::set("FAKE_LLAMA_REASONING", "Let me think about it step by step");
    let env_log = EnvGuard::set("FAKE_LLAMA_REQUEST_LOG", &req_log);
    let env_echo = EnvGuard::set("FAKE_LLAMA_ECHO_PARAMS", "0");
    let env_timings = EnvGuard::unset("FAKE_LLAMA_TIMINGS");
    let env_tokens = EnvGuard::unset("FAKE_LLAMA_TOKENS");
    let env_error = EnvGuard::unset("FAKE_LLAMA_ERROR");

    let ui = Rc::clone(&h.ui);
    click(&ui, "Use This Workspace");
    assert!(!h.app().get_show_chooser());

    // ----- Top bar spacing + icon/label vertical alignment -----
    {
        let refresh = find_role(&ui, AccessibleRole::Button, "Refresh").expect("top bar Refresh button");
        let pos = refresh.absolute_position();
        let size = refresh.size();
        assert!((size.height - 34.0).abs() < 1.0, "toolbar button height: {size:?}");
        let center_y = pos.y + size.height / 2.0;
        assert!(
            (center_y - 32.0).abs() <= 2.0,
            "top bar info must be vertically centered in the 64px bar (center_y={center_y}, pos={pos:?}, size={size:?})"
        );
        assert!(pos.y >= 12.0, "top bar content needs breathing room from the top edge: {pos:?}");
        // The leading icon of the button is vertically centered on the same axis as the button.
        let icons = refresh.query_descendants().match_accessible_role(AccessibleRole::Image).find_all();
        let icon = icons.first().expect("toolbar button exposes its icon image");
        let icon_pos = icon.absolute_position();
        let icon_size = icon.size();
        let icon_center = icon_pos.y + icon_size.height / 2.0;
        assert!(
            (icon_center - center_y).abs() <= 1.5,
            "button icon must be vertically centered: icon center {icon_center}, button center {center_y}"
        );
        assert!(
            (icon_size.height - 16.0).abs() < 1.0,
            "toolbar icon has the standard 16px size: {icon_size:?}"
        );
        let settings = find_role(&ui, AccessibleRole::Button, "Settings").expect("top bar Settings button");
        let settings_center = settings.absolute_position().y + settings.size().height / 2.0;
        assert!((settings_center - center_y).abs() <= 1.0, "toolbar buttons share the same vertical center");
        save_png(&ui, "42_top_bar_spacing.png");
    }

    // ----- Start the fake server and open the chat window -----
    click_nth(&ui, "Think Chat", 0);
    click(&ui, "Start");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "running"),
        "fake llama-server did not start: {:?} ({})",
        h.app().get_runtime_state(),
        h.app().get_runtime_error()
    );
    let pid = runtime_pid(&h.app()).unwrap();
    guard.track(pid);
    click(&ui, "Chat");
    let chat_win = h
        .ctl
        .borrow()
        .chat_window_weak_for_test()
        .expect("chat window created")
        .upgrade()
        .expect("chat window alive");
    chat_win.window().set_size(slint::LogicalSize::new(1180.0, 860.0));
    testing::mock_elapsed_time(std::time::Duration::from_millis(80));

    // ----- Plain Enter inserts a newline; whitespace does not send -----
    chat_type(&chat_win, "Chat message", "Hello think");
    chat_focus_composer(&chat_win);
    chat_dispatch_key(&chat_win, "\n");
    assert!(!h.app().get_chat_streaming(), "plain Enter must not send");
    assert_eq!(h.app().get_chat_messages().row_count(), 0, "plain Enter must not send");
    let typed = h.app().get_chat_input().to_string();
    assert!(typed.contains('\n'), "plain Enter inserts a newline in the composer: {typed:?}");
    assert_eq!(typed.replace('\n', ""), "Hello think", "newline is inserted without losing the text: {typed:?}");

    chat_type(&chat_win, "Chat message", "   ");
    chat_focus_composer(&chat_win);
    assert!(!h.app().get_chat_can_send());
    chat_dispatch_modifier_enter(&chat_win, slint::platform::Key::Control);
    assert!(!h.app().get_chat_streaming(), "whitespace-only input is not sent by Cmd/Ctrl+Enter");
    assert_eq!(h.app().get_chat_messages().row_count(), 0);

    // ----- Cmd/Ctrl+Enter sends (Slint `control` modifier) -----
    chat_type(&chat_win, "Chat message", "Hello think");
    chat_focus_composer(&chat_win);
    assert!(h.app().get_chat_can_send());
    chat_dispatch_modifier_enter(&chat_win, slint::platform::Key::Control);
    {
        let app = h.app();
        assert!(app.get_chat_streaming(), "Cmd/Ctrl+Enter sends without clicking Send");
        assert_eq!(app.get_chat_input(), "", "composer cleared after shortcut send");
        let bubbles = bubble_rows(&app);
        assert_eq!(bubbles.len(), 2, "user bubble + streaming assistant bubble");
        assert_eq!(bubbles[0].role, "user");
        assert_eq!(bubbles[0].text, "Hello think");
        assert_eq!(bubbles[1].role, "assistant");
        assert_eq!(bubbles[1].meta_kind, "streaming");
        assert!(chat_find(&chat_win, AccessibleRole::Button, "Stop generation").is_some());
    }

    // Thinking streams separately from the answer and starts expanded.
    assert!(
        chat_pump_until(std::time::Duration::from_secs(10), || {
            bubble_rows(&h.app())
                .last()
                .is_some_and(|b| b.role == "assistant" && !b.thinking.is_empty() && b.meta_kind == "streaming")
        }),
        "thinking deltas did not stream into the separate thinking field: {:?}",
        bubble_rows(&h.app()).last().map(|b| (b.text.to_string(), b.thinking.to_string()))
    );
    {
        let bubbles = bubble_rows(&h.app());
        let assistant = bubbles.last().unwrap();
        assert!(assistant.text.is_empty(), "answer stays empty while only thinking arrived: {:?}", assistant.text);
        assert!(assistant.thinking.starts_with("Let"), "thinking: {:?}", assistant.thinking);
        assert!(assistant.thinking_label.starts_with("Thinking · "), "label: {}", assistant.thinking_label);
        assert!(assistant.thinking_streaming);
        let hide = chat_find(&chat_win, AccessibleRole::Button, "Hide thinking")
            .expect("thinking header is expanded while streaming");
        assert_eq!(hide.accessible_expanded(), Some(true), "toggle reports expanded state");
        assert!(chat_find(&chat_win, AccessibleRole::TextInput, "Assistant thinking: Let me think about it step by step").is_none(), "partial thinking text differs while streaming");
        save_window_png(&chat_win, "43_d4_chat_thinking_streaming.png");
    }
    // Shortcut is ignored while a response is streaming.
    chat_type(&chat_win, "Chat message", "while streaming");
    assert!(!h.app().get_chat_can_send());
    chat_dispatch_modifier_enter(&chat_win, slint::platform::Key::Control);
    assert_eq!(h.app().get_chat_messages().row_count(), 2, "no send while streaming");
    chat_type(&chat_win, "Chat message", "");

    assert!(
        chat_pump_until(std::time::Duration::from_secs(20), || !h.app().get_chat_streaming()),
        "thinking response did not finish: {:?}",
        h.app().get_chat_error()
    );
    {
        let app = h.app();
        assert_eq!(app.get_chat_error(), "");
        let bubbles = bubble_rows(&app);
        assert_eq!(bubbles.len(), 2);
        let assistant = &bubbles[1];
        assert_eq!(assistant.text, "Fake reply to: Hello think", "answer contains only content deltas");
        assert!(!assistant.text.contains("Let me"), "thinking is never merged into the answer: {}", assistant.text);
        assert_eq!(assistant.thinking, "Let me think about it step by step");
        assert_eq!(assistant.thinking_label, "Thinking · 34 chars");
        assert!(!assistant.thinking_streaming);
        assert_eq!(assistant.meta_kind, "server", "server timings still work alongside thinking: {}", assistant.meta);
        assert!(assistant.meta.contains("tok/s · server timings"), "meta: {}", assistant.meta);
        assert!(assistant.meta.contains("13 tokens"), "8 thinking + 5 answer tokens counted: {}", assistant.meta);
        assert!(assistant.meta.contains("TTFT "), "meta: {}", assistant.meta);
    }

    // Finished thinking is collapsed by default; the toggle expands/collapses it.
    {
        let show = chat_find(&chat_win, AccessibleRole::Button, "Show thinking")
            .expect("finished thinking is collapsed by default");
        assert_eq!(show.accessible_expanded(), Some(false));
        assert_eq!(show.accessible_description(), Some("Thinking · 34 chars".into()));
        assert!(chat_find(&chat_win, AccessibleRole::Button, "Hide thinking").is_none());
        assert!(
            chat_find(&chat_win, AccessibleRole::TextInput, "Assistant thinking: Let me think about it step by step").is_none(),
            "collapsed thinking text is hidden"
        );
        save_window_png(&chat_win, "44_d4_chat_thinking_collapsed.png");

        // Chat texts are read-only selectable text inputs (copy/select-all work natively).
        let user_text = chat_find(&chat_win, AccessibleRole::TextInput, "You: Hello think")
            .expect("user bubble text is a selectable text input");
        assert_eq!(user_text.accessible_value().as_deref(), Some("Hello think"));
        assert_eq!(user_text.accessible_read_only(), Some(true), "user bubble text is read-only");
        let answer_text = chat_find(&chat_win, AccessibleRole::TextInput, "Assistant: Fake reply to: Hello think")
            .expect("assistant answer is a selectable text input");
        assert_eq!(answer_text.accessible_value().as_deref(), Some("Fake reply to: Hello think"));
        assert_eq!(answer_text.accessible_read_only(), Some(true), "answer text is read-only");
        let answer_pos = answer_text.absolute_position();

        // Native OS select-all + copy on the answer bubble (Cmd/Ctrl+A, Cmd/Ctrl+C).
        answer_text.mock_single_click(PointerEventButton::Left);
        testing::mock_elapsed_time(std::time::Duration::from_millis(30));
        chat_dispatch_with_modifier(&chat_win, slint::platform::Key::Control, "a");
        chat_dispatch_with_modifier(&chat_win, slint::platform::Key::Control, "c");
        assert_eq!(
            chat_clipboard_text(&chat_win).as_deref(),
            Some("Fake reply to: Hello think"),
            "Cmd/Ctrl+A then Cmd/Ctrl+C copies the whole answer bubble text"
        );
        assert_eq!(
            bubble_rows(&h.app())[1].text,
            "Fake reply to: Hello think",
            "selecting/copying never edits the read-only bubble"
        );

        chat_click(&chat_win, "Show thinking");
        let hide = chat_find(&chat_win, AccessibleRole::Button, "Hide thinking")
            .expect("clicking the header expands thinking");
        assert_eq!(hide.accessible_expanded(), Some(true));
        let thinking_text = chat_find(&chat_win, AccessibleRole::TextInput, "Assistant thinking: Let me think about it step by step")
            .expect("expanded thinking text is a selectable text input");
        assert_eq!(thinking_text.accessible_value().as_deref(), Some("Let me think about it step by step"));
        assert_eq!(thinking_text.accessible_read_only(), Some(true), "thinking text is read-only");
        let thinking_pos = thinking_text.absolute_position();
        assert!(
            thinking_pos.y + thinking_text.size().height <= answer_pos.y + 1.0,
            "thinking section sits above the answer: thinking at {thinking_pos:?} h={}, answer at {answer_pos:?}",
            thinking_text.size().height
        );
        assert!(thinking_pos.x >= 0.0 && thinking_pos.x < 1180.0, "thinking inside the window: {thinking_pos:?}");
        // Thinking text is selectable/copyable too.
        thinking_text.mock_single_click(PointerEventButton::Left);
        testing::mock_elapsed_time(std::time::Duration::from_millis(30));
        chat_dispatch_with_modifier(&chat_win, slint::platform::Key::Control, "a");
        chat_dispatch_with_modifier(&chat_win, slint::platform::Key::Control, "c");
        assert_eq!(
            chat_clipboard_text(&chat_win).as_deref(),
            Some("Let me think about it step by step"),
            "Cmd/Ctrl+A then Cmd/Ctrl+C copies the thinking text"
        );
        save_window_png(&chat_win, "45_d4_chat_thinking_expanded.png");

        chat_click(&chat_win, "Hide thinking");
        assert!(chat_find(&chat_win, AccessibleRole::Button, "Show thinking").is_some(), "toggling again collapses thinking");
        assert!(
            chat_find(&chat_win, AccessibleRole::TextInput, "Assistant thinking: Let me think about it step by step").is_none(),
            "collapsed thinking text is hidden again"
        );
    }

    // ----- Second turn via Meta+Enter: history carries the answer only, never thinking -----
    chat_type(&chat_win, "Chat message", "Second via meta");
    chat_focus_composer(&chat_win);
    chat_dispatch_modifier_enter(&chat_win, slint::platform::Key::Meta);
    assert!(h.app().get_chat_streaming(), "Meta+Enter also sends");
    assert!(
        chat_pump_until(std::time::Duration::from_secs(20), || !h.app().get_chat_streaming()),
        "second response did not finish: {:?}",
        h.app().get_chat_error()
    );
    {
        let app = h.app();
        assert_eq!(app.get_chat_error(), "");
        let bubbles = bubble_rows(&app);
        assert_eq!(bubbles.len(), 4);
        assert_eq!(bubbles[2].text, "Second via meta");
        assert_eq!(bubbles[3].text, "Fake reply to: Second via meta");
        assert_eq!(bubbles[3].thinking, "Let me think about it step by step");
        let log = read_json_lines(&req_log);
        assert_eq!(log.len(), 2);
        let messages = log[1]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3, "user + assistant history + new user: {messages:?}");
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["content"], "Hello think");
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(messages[1]["content"], "Fake reply to: Hello think");
        assert_eq!(messages[2]["role"], "user");
        assert_eq!(messages[2]["content"], "Second via meta");
        assert!(
            !messages[1].to_string().contains("Let me think"),
            "thinking is never sent back as history content: {:?}",
            messages[1]
        );
    }
    assert_eq!(fs::read_to_string(&profile_path).unwrap(), profile_before, "the profile JSON was never modified by chat");

    // ----- Cleanup: close chat, stop the profile, verify the port is released -----
    chat_click(&chat_win, "Close chat");
    assert_eq!(h.app().get_chat_messages().row_count(), 0);
    click(&ui, "Stop");
    assert!(pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "stopped"));
    assert!(wait_pid_gone(pid, std::time::Duration::from_secs(3)));
    guard.pids.clear();
    assert!(wait_port_released(port, std::time::Duration::from_secs(5)));
    drop(env_delay);
    drop(env_reasoning);
    drop(env_log);
    drop(env_echo);
    drop(env_timings);
    drop(env_tokens);
    drop(env_error);
}

#[test]
fn ui_fermion_backend_model_selector_preset_and_version_warning() {
    if !cfg!(unix) {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let lab = tmp.path().join("lab");
    let bin = lab.join("fermion/bin");
    fs::create_dir_all(&bin).unwrap();
    let exe = bin.join("fermion");
    // A fake Fermion launcher reporting a version that differs from the VCG.
    fs::write(&exe, "#!/bin/sh\necho 'fermion 0.3.99'\n").unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let models = tmp.path().join("fermion-models");
    fs::create_dir_all(&models).unwrap();
    fs::write(models.join("neutrino-2-mac.weights"), b"weights").unwrap();
    let hf = tmp.path().join("hf-cache");
    fs::create_dir_all(&hf).unwrap();
    let _env_models = EnvGuard::set("FERMION_MODEL_DIR", &models);
    let _env_hf = EnvGuard::set("HF_HUB_CACHE", &hf);
    fs::create_dir_all(lab.join("backends")).unwrap();
    fs::create_dir_all(lab.join("profiles")).unwrap();
    fs::create_dir_all(lab.join("system-prompts")).unwrap();
    fs::write(
        lab.join("backends/fermion-0-3-45.json"),
        serde_json::json!({
            "schema_version": 1,
            "id": "fermion-0-3-45",
            "name": "Fermion (v0.3.45)",
            "adapter": "fermion",
            "directory": bin.to_string_lossy()
        })
        .to_string(),
    )
    .unwrap();

    let config_dir = tmp.path().join("config");
    let h = Harness::start(&config_dir, Some(&lab));
    let ui = Rc::clone(&h.ui);
    click(&ui, "Use This Workspace");
    assert!(!h.app().get_show_chooser());
    {
        let app = h.app();
        let backends = app.get_backends();
        assert_eq!(backends.row_count(), 1);
        let row = backends.row_data(0).unwrap();
        assert_eq!(row.adapter, "Fermion (v0.3.45)");
        assert!(row.ok);
        assert!(row.warning, "mismatched runtime version should show a non-blocking warning");
        assert!(row.warning_text.contains("0.3.99") && row.warning_text.contains("v0.3.45"), "{}", row.warning_text);
    }

    // New profile: first backend is Fermion; model selector lists downloaded models only.
    click(&ui, "New Profile");
    {
        let app = h.app();
        assert_eq!(app.get_draft_model_kind(), "fermion");
        assert!(app.get_draft_schema_label().contains("Fermion"));
        assert!(app.get_runtime_compat_warning().contains("possible minor integration instability"), "{}", app.get_runtime_compat_warning());
        let labels = app.get_model_quick_labels();
        let labels: Vec<String> = (0..labels.row_count())
            .map(|i| labels.row_data(i).unwrap().to_string())
            .collect();
        assert!(labels.iter().any(|l| l.contains("Neutrino-2")), "downloaded model missing: {labels:?}");
        assert!(!labels.iter().any(|l| l.to_ascii_lowercase().contains("phonon")), "speech models must be excluded: {labels:?}");
    }
    type_into(&ui, "Name", "Neutrino-2 UI");
    type_into(&ui, "Model path", "neutrino-2");
    {
        let app = h.app();
        assert_eq!(app.get_error_model(), "");
        // Preset: Neutrino-2 defaults to ctx = 131072.
        let options = app.get_options();
        let ctx = (0..options.row_count())
            .filter_map(|i| options.row_data(i))
            .find(|o| o.key == "ctx")
            .expect("ctx option row");
        assert_eq!(ctx.value_text, "131072");
        assert!(ctx.is_set);
        assert_eq!(ctx.preset_labels.row_count(), 3);
        let preview = app.get_command_preview();
        assert!(preview.contains("serve neutrino-2"), "{preview}");
        assert!(preview.contains("--ctx 131072"), "{preview}");
    }
    click(&ui, "Save Profile");
    let saved_path = lab.join("profiles/neutrino-2-ui.json");
    assert!(saved_path.exists(), "saved profile file missing");
    let saved: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&saved_path).unwrap()).unwrap();
    assert_eq!(saved["backend"], "fermion-0-3-45");
    assert_eq!(saved["model"], "neutrino-2");
    assert_eq!(saved["options"]["ctx"], 131072);
}

#[test]
fn ui_mlx_backend_model_selector_preset_and_profile_save() {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let lab = tmp.path().join("lab");
    let bin = lab.join("mlx-vlm/.venv/bin");
    fs::create_dir_all(&bin).unwrap();
    let exe = bin.join("python");
    fs::write(
        &exe,
        "#!/bin/sh\nif [ \"$1\" = \"-c\" ]; then echo 0.8.6; exit 0; fi\nexit 0\n",
    )
    .unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let snapshot = lab.join("models/minicpm5-15b-mlx");
    fs::create_dir_all(&snapshot).unwrap();
    fs::write(snapshot.join("config.json"), r#"{"model_type":"minicpm5_moe"}"#).unwrap();
    fs::write(snapshot.join("tokenizer.json"), b"{}").unwrap();
    fs::write(snapshot.join("tokenizer_config.json"), b"{}").unwrap();
    fs::write(snapshot.join("model.safetensors"), b"weights").unwrap();
    fs::create_dir_all(lab.join("backends")).unwrap();
    fs::create_dir_all(lab.join("profiles")).unwrap();
    fs::create_dir_all(lab.join("system-prompts")).unwrap();
    fs::write(
        lab.join("backends/mlx-vlm.json"),
        serde_json::json!({
            "schema_version": 1,
            "id": "mlx-vlm",
            "name": "MLX-VLM (v0.8.6)",
            "adapter": "mlx-vlm",
            "directory": "mlx-vlm/.venv/bin"
        })
        .to_string(),
    )
    .unwrap();

    let config_dir = tmp.path().join("config");
    let h = Harness::start(&config_dir, Some(&lab));
    let ui = Rc::clone(&h.ui);
    click(&ui, "Use This Workspace");
    assert!(!h.app().get_show_chooser());
    {
        let app = h.app();
        let backends = app.get_backends();
        assert_eq!(backends.row_count(), 1);
        let row = backends.row_data(0).unwrap();
        assert_eq!(row.adapter, "MLX-VLM (v0.8.6)");
        assert!(row.ok);
        assert!(!row.warning);
    }

    click(&ui, "New Profile");
    {
        let app = h.app();
        assert_eq!(app.get_draft_model_kind(), "mlx");
        assert!(app.get_draft_schema_label().contains("MLX-VLM"));
        let labels = app.get_model_quick_labels();
        let labels: Vec<String> = (0..labels.row_count())
            .map(|i| labels.row_data(i).unwrap().to_string())
            .collect();
        assert!(labels.iter().any(|l| l.contains("minicpm5-15b-mlx")), "MLX snapshot missing: {labels:?}");
    }
    type_into(&ui, "Name", "MiniCPM5 MLX UI");
    type_into(&ui, "Model path", "models/minicpm5-15b-mlx");
    {
        let app = h.app();
        assert_eq!(app.get_error_model(), "");
        let options = app.get_options();
        let rows: Vec<_> = (0..options.row_count()).filter_map(|i| options.row_data(i)).collect();
        let get = |key: &str| rows.iter().find(|o| o.key == key).unwrap_or_else(|| panic!("missing option {key}: {rows:?}"));
        assert!(get("enable_thinking").bool_value);
        assert!(get("enable_thinking").is_set);
        assert_eq!(get("thinking_budget").value_text, "512");
        assert_eq!(get("max_tokens").value_text, "4096");
        assert_eq!(get("temperature").value_text, "1.0");
        assert_eq!(get("top_p").value_text, "0.95");
        assert_eq!(get("min_p").value_text, "0.0");
        let preview = app.get_command_preview();
        assert!(preview.contains("-m mlx_vlm.server"), "{preview}");
        assert!(preview.contains("--enable-thinking"), "{preview}");
        assert!(preview.contains("--thinking-budget 512"), "{preview}");
        assert!(preview.contains("--max-tokens 4096"), "{preview}");
        assert!(!preview.contains("--temperature"), "chat-only sampling must not be on the command line: {preview}");
    }
    click(&ui, "Save Profile");
    let saved_path = lab.join("profiles/minicpm5-mlx-ui.json");
    assert!(saved_path.exists(), "saved profile file missing");
    let saved: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&saved_path).unwrap()).unwrap();
    assert_eq!(saved["backend"], "mlx-vlm");
    assert_eq!(saved["model"], "models/minicpm5-15b-mlx");
    assert_eq!(saved["options"]["enable_thinking"], true);
    assert_eq!(saved["options"]["thinking_budget"], 512);
    assert_eq!(saved["options"]["max_tokens"], 4096);
    assert_eq!(saved["options"]["temperature"], 1.0);
}

#[test]
fn ui_mlx_chat_thinking_and_repetition_penalty_overrides() {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return;
    }
    if python_for_fake_server().is_none() {
        eprintln!("skipping MLX chat UI test: python3 is needed for the fake MLX server");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let lab = tmp.path().join("lab");
    let bin = lab.join("mlx-vlm/.venv/bin");
    fs::create_dir_all(&bin).unwrap();
    let fake_python = bin.join("python");
    fs::write(&fake_python, FAKE_MLX_PY).unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&fake_python, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let snapshot = lab.join("models/minicpm5-15b-mlx");
    fs::create_dir_all(&snapshot).unwrap();
    fs::write(snapshot.join("config.json"), r#"{"model_type":"minicpm5_moe"}"#).unwrap();
    fs::write(snapshot.join("tokenizer.json"), b"{}").unwrap();
    fs::write(snapshot.join("tokenizer_config.json"), b"{}").unwrap();
    fs::write(snapshot.join("model.safetensors"), b"weights").unwrap();
    fs::create_dir_all(lab.join("backends")).unwrap();
    fs::create_dir_all(lab.join("profiles")).unwrap();
    fs::create_dir_all(lab.join("system-prompts")).unwrap();
    fs::write(
        lab.join("backends/mlx-vlm.json"),
        serde_json::json!({
            "schema_version": 1, "id": "mlx-vlm", "name": "MLX-VLM (v0.8.6)",
            "adapter": "mlx-vlm", "directory": "mlx-vlm/.venv/bin"
        })
        .to_string(),
    )
    .unwrap();
    let port = free_loopback_port();
    let profile_path = lab.join("profiles/minicpm5-mlx-chat.json");
    fs::write(
        &profile_path,
        serde_json::json!({
            "schema_version": 1, "id": "minicpm5-mlx-chat", "name": "MiniCPM5 MLX Chat",
            "backend": "mlx-vlm", "model": "models/minicpm5-15b-mlx",
            "host": "127.0.0.1", "port": port,
            "options": {
                "enable_thinking": true,
                "thinking_budget": 512,
                "max_tokens": 4096,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "repetition_penalty": 1.05
            },
            "extra_args": []
        })
        .to_string(),
    )
    .unwrap();
    let profile_before = fs::read_to_string(&profile_path).unwrap();
    let req_log = tmp.path().join("mlx-requests.jsonl");
    let config_dir = tmp.path().join("config");
    let mut guard = PidGuard::new();
    let _env_log = EnvGuard::set("FAKE_MLX_REQUEST_LOG", &req_log);

    let h = Harness::start(&config_dir, Some(&lab));
    let ui = Rc::clone(&h.ui);
    click(&ui, "Use This Workspace");
    assert!(!h.app().get_show_chooser());
    click_nth(&ui, "MiniCPM5 MLX Chat", 0);
    click(&ui, "Start");
    assert!(
        pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "running"),
        "fake MLX server did not become ready: {:?} ({})",
        h.app().get_runtime_state(),
        h.app().get_runtime_error()
    );
    let pid = runtime_pid(&h.app()).unwrap();
    guard.track(pid);
    click(&ui, "Chat");
    let chat_win = h
        .ctl
        .borrow()
        .chat_window_weak_for_test()
        .expect("chat window created")
        .upgrade()
        .expect("chat window alive");
    chat_win.window().set_size(slint::LogicalSize::new(1180.0, 860.0));
    testing::mock_elapsed_time(std::time::Duration::from_millis(80));
    {
        let app = h.app();
        assert!(app.get_chat_show_repetition_penalty());
        assert!(!app.get_chat_show_repeat_penalty());
        assert!(app.get_chat_show_thinking_controls());
        assert_eq!(app.get_chat_param_repetition_penalty(), "1.05");
        assert!(app.get_chat_param_enable_thinking());
        assert_eq!(app.get_chat_param_thinking_budget(), "512");
        assert_eq!(app.get_chat_param_max_tokens(), "4096");
        let note = app.get_chat_params_defaults_note().to_string();
        assert!(note.contains("repetition_penalty 1.05"), "{note}");
        assert!(note.contains("enable_thinking on"), "{note}");
        assert!(note.contains("thinking_budget 512"), "{note}");
    }

    // Thinking budget must stay below max_tokens while thinking is enabled.
    chat_type(&chat_win, "Parameter thinking_budget", "5000");
    {
        let app = h.app();
        let error = app.get_chat_params_error().to_string();
        assert!(error.contains("Thinking budget") && error.contains("smaller than Max tokens"), "{error}");
        assert!(app.get_chat_show_thinking_controls());
    }
    chat_type(&chat_win, "Parameter thinking_budget", "512");
    assert_eq!(h.app().get_chat_params_error(), "");

    // Override thinking off + repetition_penalty for this chat session.
    chat_click(&chat_win, "Parameter enable_thinking");
    assert!(!h.app().get_chat_param_enable_thinking());
    chat_type(&chat_win, "Parameter repetition_penalty", "1.1");
    chat_type(&chat_win, "Chat message", "Ciao MLX");
    assert!(h.app().get_chat_can_send(), "valid params + input enable Send");
    chat_click(&chat_win, "Send");
    assert!(
        chat_pump_until(std::time::Duration::from_secs(10), || !h.app().get_chat_streaming()),
        "MLX chat response did not finish: {:?}",
        h.app().get_chat_error()
    );
    let log = read_json_lines(&req_log);
    assert_eq!(log.len(), 1);
    assert_eq!(log[0]["repetition_penalty"], 1.1);
    assert!(log[0].get("repeat_penalty").is_none(), "llama.cpp field must not leak into MLX: {}", log[0]);
    assert_eq!(log[0]["enable_thinking"], false);
    assert_eq!(log[0]["thinking_budget"], 512);
    assert_eq!(log[0]["max_tokens"], 4096);

    // Toggle thinking back on and send again: explicit true override is sent.
    chat_click(&chat_win, "Parameter enable_thinking");
    assert!(h.app().get_chat_param_enable_thinking());
    chat_type(&chat_win, "Chat message", "Secondo messaggio");
    chat_click(&chat_win, "Send");
    assert!(
        chat_pump_until(std::time::Duration::from_secs(10), || !h.app().get_chat_streaming()),
        "second MLX chat response did not finish: {:?}",
        h.app().get_chat_error()
    );
    let log = read_json_lines(&req_log);
    assert_eq!(log.len(), 2);
    assert_eq!(log[1]["enable_thinking"], true);
    assert_eq!(log[1]["repetition_penalty"], 1.1);
    assert_eq!(fs::read_to_string(&profile_path).unwrap(), profile_before, "chat overrides never modify the profile JSON");

    // Reset defaults restores profile values.
    chat_click(&chat_win, "Reset defaults");
    {
        let app = h.app();
        assert_eq!(app.get_chat_param_repetition_penalty(), "1.05");
        assert!(app.get_chat_param_enable_thinking());
        assert_eq!(app.get_chat_param_thinking_budget(), "512");
        assert_eq!(app.get_chat_params_error(), "");
    }

    chat_click(&chat_win, "Close chat");
    click(&ui, "Stop");
    assert!(pump_until(std::time::Duration::from_secs(10), || h.app().get_runtime_state() == "stopped"));
    assert!(wait_pid_gone(pid, std::time::Duration::from_secs(3)));
    guard.pids.clear();
    assert!(wait_port_released(port, std::time::Duration::from_secs(5)));
}

