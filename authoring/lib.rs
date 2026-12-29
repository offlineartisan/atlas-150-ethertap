//! Workbench and standalone entry points share a single native editor.
pub mod app;
pub mod audio;
pub mod clip_io;
pub mod common;
pub mod console;
pub mod device;
pub mod engine;
pub mod history;
pub mod node_bus;
mod panel;
pub mod shelf;
#[cfg(test)]
mod tests;
mod wb_theme;
pub mod workbench_state;
use gedk::prelude::*;

pub const DESIGN: &str = wb_theme::design_for(device::ID);
pub fn window_options() -> WindowOptions {
    WindowOptions {
        title: format!(
            "Atlas {:03} / {}  ·  {}",
            device::ID,
            device::TITLE,
            device::REPO
        ),
        width: 752,
        height: 346,
        resizable: false,
        ..Default::default()
    }
}
pub fn create_app(app: &mut App) -> Entity<app::AppView> {
    app.set_theme_family(ThemeFamily::Workbench);
    let _ = app.load_bundled_fonts();
    app.new_entity(app::AppView::new)
}
pub mod jack;
pub mod live;
pub mod record;
pub mod stereo;
pub mod stream;
