mod app_icon;
mod epi_integration;
mod event_loop_context;
pub mod run;

pub mod viewport_hooks;

#[cfg(target_os = "macos")]
pub(crate) mod macos;

/// File storage which can be used by native backends.
#[cfg(feature = "persistence")]
pub mod file_storage;

pub(crate) mod winit_integration;

// OpenHarmony uses its own direct-EGL glow integration instead of the
// glutin-based one (glutin is not built for OHOS at all, see Cargo.toml).
#[cfg(all(
    feature = "glow",
    not(all(target_os = "linux", target_env = "ohos"))
))]
mod glow_integration;

#[cfg(all(
    feature = "glow",
    all(target_os = "linux", target_env = "ohos")
))]
mod ohos_integration;

#[cfg(feature = "wgpu_no_default_features")]
mod wgpu_integration;
