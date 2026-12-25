//! OpenHarmony (OHOS) integration for eframe: direct-EGL glow rendering, no glutin.
//!
//! OHOS applications are driven by the ability framework: the `#[ability]` entry
//! point registers callbacks and returns, and winit's OHOS backend is
//! register-and-return. `run.rs` therefore hands a `WinitAppWrapper` to
//! [`winit::platform::ohos::EventLoopExtOpenHarmony::run_app_openharmony`],
//! which registers the handler and returns immediately.
//!
//! Only the root viewport is rendered: OHOS provides a single native window
//! (the ArkUI XComponent surface), so child viewports are not supported.
//! Rendering goes through EGL directly (see the [`egl`] module below), which
//! mirrors the proven M3 bring-up pipeline.
//!
//! The OHOS backend delivers `WindowRedraw` on every vsync and turns it into
//! `RedrawRequested` only while a redraw is pending, so frame pacing works via
//! `Window::request_redraw` and the event-loop waker, exactly like the M3 demo.

// Direct EGL FFI and raw-handle extraction require `unsafe`.
#![expect(unsafe_code)]

use std::{ffi::c_void, sync::Arc, time::Instant};

use winit::{
    event_loop::{ActiveEventLoop, EventLoop, EventLoopProxy},
    window::{Window, WindowId},
};

use egui::{ViewportId, ViewportInfo};
use egui_winit::ActionRequested;
#[cfg(feature = "accesskit")]
use egui_winit::accesskit_winit;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use super::{
    epi_integration,
    winit_integration::{EventResult, PassMode, UserEvent, WinitApp, create_egui_context},
};
use crate::epaint::textures::TexturesDelta;
use crate::{
    App, AppCreator, CreationContext, NativeOptions, Result,
    maybe_attach_inspection_plugin, native::epi_integration::EpiIntegration,
};

// ----------------------------------------------------------------------------
// Minimal direct-EGL bindings for OpenHarmony (no khronos-egl / glutin).

mod egl {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr;

    type EGLDisplay = *mut c_void;
    type EGLConfig = *mut c_void;
    type EGLContext = *mut c_void;
    type EGLSurface = *mut c_void;
    type EGLNativeDisplayType = *mut c_void;
    type EGLNativeWindowType = *mut c_void;
    type EGLint = i32;
    type EGLBoolean = u32;
    type EGLenum = u32;

    const EGL_TRUE: EGLBoolean = 1;
    const EGL_NONE: EGLint = 0x3038;
    const EGL_RED_SIZE: EGLint = 0x3024;
    const EGL_GREEN_SIZE: EGLint = 0x3023;
    const EGL_BLUE_SIZE: EGLint = 0x3022;
    const EGL_ALPHA_SIZE: EGLint = 0x3021;
    const EGL_SURFACE_TYPE: EGLint = 0x3033;
    const EGL_WINDOW_BIT: EGLint = 0x0004;
    const EGL_RENDERABLE_TYPE: EGLint = 0x3040;
    const EGL_OPENGL_ES3_BIT: EGLint = 0x0000_0040;
    const EGL_CONTEXT_CLIENT_VERSION: EGLint = 0x3098;
    const EGL_OPENGL_ES_API: EGLenum = 0x30A0;

    #[link(name = "EGL")]
    unsafe extern "C" {
        fn eglGetDisplay(display_id: EGLNativeDisplayType) -> EGLDisplay;
        fn eglInitialize(display: EGLDisplay, major: *mut EGLint, minor: *mut EGLint)
            -> EGLBoolean;
        fn eglBindAPI(api: EGLenum) -> EGLBoolean;
        fn eglChooseConfig(
            display: EGLDisplay,
            attrib_list: *const EGLint,
            configs: *mut EGLConfig,
            config_size: EGLint,
            num_config: *mut EGLint,
        ) -> EGLBoolean;
        fn eglCreateContext(
            display: EGLDisplay,
            config: EGLConfig,
            share_context: EGLContext,
            attrib_list: *const EGLint,
        ) -> EGLContext;
        fn eglCreateWindowSurface(
            display: EGLDisplay,
            config: EGLConfig,
            win: EGLNativeWindowType,
            attrib_list: *const EGLint,
        ) -> EGLSurface;
        fn eglMakeCurrent(
            display: EGLDisplay,
            draw: EGLSurface,
            read: EGLSurface,
            ctx: EGLContext,
        ) -> EGLBoolean;
        fn eglSwapInterval(display: EGLDisplay, interval: EGLint) -> EGLBoolean;
        fn eglSwapBuffers(display: EGLDisplay, surface: EGLSurface) -> EGLBoolean;
        fn eglQueryString(display: EGLDisplay, name: EGLint) -> *const std::ffi::c_char;
        fn eglDestroySurface(display: EGLDisplay, surface: EGLSurface) -> EGLBoolean;
        fn eglDestroyContext(display: EGLDisplay, ctx: EGLContext) -> EGLBoolean;
        fn eglTerminate(display: EGLDisplay) -> EGLBoolean;
        fn eglGetProcAddress(procname: *const c_char) -> *mut c_void;
        fn eglGetError() -> EGLint;
    }

    /// A live EGL window surface. Copyable raw handle; ownership stays with
    /// [`EglSystem::destroy_surface`].
    #[derive(Clone, Copy)]
    pub(super) struct EglSurface {
        raw: EGLSurface,
    }

    /// One EGL display + config + ES3 context, shared by every window surface.
    ///
    /// The GL context (and every GL object living in it, such as the egui_glow
    /// painter's textures) survives surface destruction, so suspend/resume
    /// cycles only need to recreate the [`EglSurface`].
    pub(super) struct EglSystem {
        display: EGLDisplay,
        config: EGLConfig,
        context: EGLContext,
    }

    impl EglSystem {
        pub(super) fn new() -> Result<Self, String> {
            // SAFETY: EGL is an extern C API; all calls below are thread-safe
            // and only produce process-global handles.
            unsafe {
                let display = eglGetDisplay(ptr::null_mut());
                if display.is_null() {
                    return Err(format!("eglGetDisplay failed: 0x{:x}", eglGetError()));
                }
                let mut major = 0;
                let mut minor = 0;
                if eglInitialize(display, &mut major, &mut minor) != EGL_TRUE {
                    return Err(format!("eglInitialize failed: 0x{:x}", eglGetError()));
                }
                if eglBindAPI(EGL_OPENGL_ES_API) != EGL_TRUE {
                    let err = eglGetError();
                    let _ = eglTerminate(display);
                    return Err(format!("eglBindAPI failed: 0x{err:x}"));
                }

                let config_attribs = [
                    EGL_SURFACE_TYPE,
                    EGL_WINDOW_BIT,
                    EGL_RENDERABLE_TYPE,
                    EGL_OPENGL_ES3_BIT,
                    EGL_RED_SIZE,
                    8,
                    EGL_GREEN_SIZE,
                    8,
                    EGL_BLUE_SIZE,
                    8,
                    EGL_ALPHA_SIZE,
                    8,
                    EGL_NONE,
                ];
                let mut config: EGLConfig = ptr::null_mut();
                let mut num_config = 0;
                if eglChooseConfig(
                    display,
                    config_attribs.as_ptr(),
                    &mut config,
                    1,
                    &mut num_config,
                ) != EGL_TRUE
                    || num_config == 0
                    || config.is_null()
                {
                    let err = eglGetError();
                    let _ = eglTerminate(display);
                    return Err(format!("eglChooseConfig failed: 0x{err:x}"));
                }

                let context_attribs = [EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE];
                let context = eglCreateContext(
                    display,
                    config,
                    ptr::null_mut(),
                    context_attribs.as_ptr(),
                );
                if context.is_null() {
                    let err = eglGetError();
                    let _ = eglTerminate(display);
                    return Err(format!("eglCreateContext failed: 0x{err:x}"));
                }

                log::info!("OHOS eframe: EGL {major}.{minor} initialized");
                // Who actually renders: a GPU driver name here, a software rasterizer
                // (SwiftShader/pixman) would explain a low frame rate.
                const EGL_VENDOR: EGLint = 0x3053;
                const EGL_VERSION: EGLint = 0x3054;
                for (name, label) in [(EGL_VENDOR, "vendor"), (EGL_VERSION, "version")] {
                    let value = eglQueryString(display, name);
                    if !value.is_null() {
                        let text = std::ffi::CStr::from_ptr(value).to_string_lossy();
                        log::info!("OHOS eframe: EGL {label} {text}");
                    }
                }
                Ok(Self {
                    display,
                    config,
                    context,
                })
            }
        }

        /// Create a window surface bound to the OHOS native window behind the
        /// winit [`Window`](crate::winit::window::Window)'s raw handle.
        pub(super) fn create_window_surface(
            &self,
            native_window: *mut c_void,
        ) -> Result<EglSurface, String> {
            // SAFETY: `native_window` is a live OHOS native window
            // (the winit XComponent surface), valid until `Suspended`.
            unsafe {
                let surface =
                    eglCreateWindowSurface(self.display, self.config, native_window, ptr::null());
                if surface.is_null() {
                    return Err(format!(
                        "eglCreateWindowSurface failed: 0x{:x}",
                        eglGetError()
                    ));
                }
                Ok(EglSurface { raw: surface })
            }
        }

        pub(super) fn make_current(&self, surface: &EglSurface) -> Result<(), String> {
            // SAFETY: `surface` was created by this `EglSystem` and not destroyed.
            unsafe {
                if eglMakeCurrent(self.display, surface.raw, surface.raw, self.context) != EGL_TRUE
                {
                    return Err(format!("eglMakeCurrent failed: 0x{:x}", eglGetError()));
                }
                // The OHOS ability already drives a vsync cadence through
                // `WindowRedraw`; don't block a second time inside eglSwapBuffers.
                let _ = eglSwapInterval(self.display, 0);
                Ok(())
            }
        }

        /// Unbind the current context (called before destroying the surface).
        pub(super) fn release_current(&self) {
            // SAFETY: releasing the current context is always allowed.
            unsafe {
                let _ = eglMakeCurrent(
                    self.display,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                );
            }
        }

        pub(super) fn swap_buffers(&self, surface: &EglSurface) -> Result<(), String> {
            // SAFETY: `surface` is a live window surface of this display.
            unsafe {
                if eglSwapBuffers(self.display, surface.raw) != EGL_TRUE {
                    return Err(format!("eglSwapBuffers failed: 0x{:x}", eglGetError()));
                }
                Ok(())
            }
        }

        pub(super) fn destroy_surface(&self, surface: EglSurface) {
            // SAFETY: `surface` was created by this `EglSystem` and is not
            // destroyed elsewhere.
            unsafe {
                let _ = eglDestroySurface(self.display, surface.raw);
            }
        }

        /// Loader for `glow::Context::from_loader_function`.
        pub(super) fn get_proc_address(&self, name: &str) -> *const c_void {
            let Ok(cname) = CString::new(name) else {
                return ptr::null();
            };
            // SAFETY: `cname` is a valid NUL-terminated C string.
            unsafe { eglGetProcAddress(cname.as_ptr()) as *const c_void }
        }

        /// A cheap, thread-safe handle to the process-wide EGL display, for
        /// the `CreationContext::get_proc_address` callback.
        pub(super) fn handle(&self) -> EglHandle {
            EglHandle {
                display: self.display,
            }
        }
    }

    impl Drop for EglSystem {
        fn drop(&mut self) {
            // SAFETY: teardown of our own EGL objects; safe to call from any state.
            unsafe {
                self.release_current();
                if !self.context.is_null() {
                    let _ = eglDestroyContext(self.display, self.context);
                }
                if !self.display.is_null() {
                    let _ = eglTerminate(self.display);
                }
            }
        }
    }

    /// Cloneable handle to the EGL display, usable from any thread.
    #[derive(Clone)]
    pub(super) struct EglHandle {
        display: EGLDisplay,
    }

    // SAFETY: the raw EGLDisplay is a process-global, thread-safe identifier.
    unsafe impl Send for EglHandle {}
    // SAFETY: `eglGetProcAddress` is thread-safe.
    unsafe impl Sync for EglHandle {}

    impl EglHandle {
        pub(super) fn get_proc_address_cstr(&self, name: &CStr) -> *const c_void {
            // SAFETY: `name` is a valid NUL-terminated C string;
            // `eglGetProcAddress` is thread-safe and may return NULL.
            unsafe { eglGetProcAddress(name.as_ptr()) as *const c_void }
        }
    }
}

// ----------------------------------------------------------------------------
// Types:

/// eframe glow integration for OpenHarmony.
///
/// The app is registered with the ability event loop by `run.rs` and then
/// driven by OHOS callbacks for the rest of the process lifetime.
pub struct OhosGlowWinitApp<'app> {
    repaint_proxy: Arc<egui::mutex::Mutex<EventLoopProxy<UserEvent>>>,
    app_name: String,
    native_options: NativeOptions,
    running: Option<OhosRunning<'app>>,

    // Note that since this `AppCreator` is FnOnce we are currently unable to
    // support re-initializing the `OhosRunning` state if the application
    // suspends and resumes.
    app_creator: Option<AppCreator<'app>>,

    /// An optional pre-existing egui context. If `Some`, it is used instead of
    /// creating a new one via [`create_egui_context`]. Taken during
    /// initialization.
    egui_ctx: Option<egui::Context>,
}

/// State that is initialized when the application first starts running via a
/// `Resumed` event. The winit OHOS backend guarantees the XComponent surface
/// exists by then (surface create precedes resume).
struct OhosRunning<'app> {
    integration: EpiIntegration,
    app: Box<dyn 'app + App>,

    /// The single OHOS window (the ArkUI XComponent window wrapper).
    window: Arc<Window>,
    window_id: WindowId,

    /// glow GL painter; its textures live in the EGL context and survive
    /// suspend/resume cycles. Must be destroyed before `egl`.
    painter: egui_glow::Painter,

    /// winit → egui event translation state (single root viewport).
    egui_winit: egui_winit::State,

    viewport_info: ViewportInfo,
    actions_requested: Vec<ActionRequested>,

    /// Any not yet applied deltas for this app.
    pending_deltas: TexturesDelta,

    /// EGL display + ES3 context; process-wide, dropped last.
    egl: egl::EglSystem,

    /// The current EGL window surface; destroyed on suspend, recreated on
    /// resume.
    surface: Option<egl::EglSurface>,
}

impl OhosGlowWinitApp<'static> {
    pub fn new(
        event_loop: &EventLoop<UserEvent>,
        app_name: &str,
        native_options: NativeOptions,
        egui_ctx: Option<egui::Context>,
        app_creator: AppCreator<'static>,
    ) -> Self {
        profiling::function_scope!();
        Self {
            repaint_proxy: Arc::new(egui::mutex::Mutex::new(event_loop.create_proxy())),
            app_name: app_name.to_owned(),
            native_options,
            running: None,
            app_creator: Some(app_creator),
            egui_ctx,
        }
    }
}

impl<'app> OhosGlowWinitApp<'app> {
    /// First `Resumed`: create the root window, EGL context, painter, and the
    /// user app.
    fn init_run_state(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        profiling::function_scope!();

        let storage = if let Some(file) = &self.native_options.persistence_path {
            epi_integration::create_storage_with_file(file)
        } else {
            epi_integration::create_storage(
                self.native_options
                    .viewport
                    .app_id
                    .as_ref()
                    .unwrap_or(&self.app_name),
            )
        };

        let egui_ctx = self
            .egui_ctx
            .take()
            .unwrap_or_else(|| create_egui_context(storage.as_deref()));

        // The winit window wraps the OHOS XComponent window. The OHOS backend
        // guarantees the native surface exists by the time `Resumed` is
        // delivered (M3-proven startup order: surface create → resume).
        let window = Arc::new(event_loop.create_window(Window::default_attributes())?);
        let window_id = window.id();

        let egl = self
            .native_egl_system()
            .map_err(egl_error)?;
        let native_window = native_window_ptr(&window).ok_or_else(|| {
            egl_error("no OHOS native window available at resume".to_owned())
        })?;
        let surface = egl
            .create_window_surface(native_window)
            .map_err(egl_error)?;
        egl.make_current(&surface).map_err(egl_error)?;

        let gl = unsafe {
            profiling::scope!("glow::Context::from_loader_function");
            // SAFETY: the loader closure only calls `eglGetProcAddress`, which
            // is always safe to call.
            Arc::new(glow::Context::from_loader_function(|s| egl.get_proc_address(s)))
        };

        let painter = egui_glow::Painter::new(
            Arc::clone(&gl),
            "",
            self.native_options.glow_options.shader_version,
            self.native_options.dithering,
        )?;

        let max_texture_side = painter.max_texture_side();

        let integration = EpiIntegration::new(
            egui_ctx.clone(),
            &window,
            &self.app_name,
            &self.native_options,
            storage,
            Some(Arc::clone(&gl)),
            None,
            #[cfg(feature = "wgpu_no_default_features")]
            None,
        );

        // OHOS has one native window: child viewports are drawn inside it, never as
        // OS windows. Say so, as the web integration does — the framework's window
        // capability follows this flag, and a viewport it wrongly thinks is native
        // draws in place while its input keeps the parent coordinates.
        integration.egui_ctx.set_embed_viewports(true);

        {
            let event_loop_proxy = Arc::clone(&self.repaint_proxy);
            integration
                .egui_ctx
                .set_request_repaint_callback(move |info| {
                    log::trace!("request_repaint_callback: {info:?}");
                    let when = Instant::now() + info.delay;
                    let cumulative_pass_nr = info.current_cumulative_pass_nr;
                    event_loop_proxy
                        .lock()
                        .send_event(UserEvent::RequestRepaint {
                            viewport_id: info.viewport_id,
                            when,
                            cumulative_pass_nr,
                        })
                        .ok();
                });
        }

        let mut egui_winit = egui_winit::State::new(
            integration.egui_ctx.clone(),
            ViewportId::ROOT,
            // `&Window` coerces to `&dyn HasDisplayHandle`.
            window.as_ref(),
            Some(window.scale_factor() as f32),
            event_loop.system_theme(),
            Some(max_texture_side),
        );
        egui_winit.set_clipboard_shortcuts(self.native_options.clipboard_shortcuts);

        let mut viewport_info = ViewportInfo::default();
        egui_winit::update_viewport_info(&mut viewport_info, &integration.egui_ctx, &window, true);

        crate::maybe_attach_inspection_plugin(
            &integration.egui_ctx,
            Some(self.app_name.clone()),
        );

        let app_creator = core::mem::take(&mut self.app_creator).ok_or_else(|| {
            crate::Error::AppCreation(Box::from(
                "OHOS eframe: single-use AppCreator has unexpectedly already been taken",
            ))
        })?;

        let egl_handle = egl.handle();
        let app: Box<dyn 'app + App> = {
            let cc = CreationContext {
                egui_ctx: integration.egui_ctx.clone(),
                integration_info: integration.frame.info().clone(),
                storage: integration.frame.storage(),
                gl: Some(Arc::clone(&gl)),
                get_proc_address: Some(Arc::new(move |name: &core::ffi::CStr| {
                    egl_handle.get_proc_address_cstr(name)
                })),
                #[cfg(feature = "wgpu_no_default_features")]
                wgpu_render_state: None,
                window: Some(Arc::clone(&window)),
                raw_display_handle: window.display_handle().map(|h| h.as_raw()),
                raw_window_handle: window.window_handle().map(|h| h.as_raw()),
            };
            profiling::scope!("app_creator");
            app_creator(&cc).map_err(crate::Error::AppCreation)?
        };

        self.running = Some(OhosRunning {
            integration,
            app,
            window,
            window_id,
            painter,
            egui_winit,
            viewport_info,
            actions_requested: Default::default(),
            pending_deltas: Default::default(),
            egl,
            surface: Some(surface),
        });

        Ok(())
    }

    /// Lazily create the EGL system; kept separate so the borrow checker sees
    /// that `self.running` is not touched while `self.native_options` is
    /// borrowed.
    fn native_egl_system(&self) -> Result<egl::EglSystem, String> {
        egl::EglSystem::new()
    }
}

impl OhosRunning<'_> {
    /// Destroy the EGL surface (suspend). The GL context and the painter's GL
    /// objects survive; only the window surface is torn down.
    fn destroy_surface(&mut self) {
        if let Some(surface) = self.surface.take() {
            self.egl.release_current();
            self.egl.destroy_surface(surface);
            log::debug!("OHOS eframe: EGL window surface destroyed");
        }
    }

    /// Recreate the EGL surface for the (possibly new) native window.
    fn recreate_surface(&mut self) -> Result<()> {
        let Some(native_window) = native_window_ptr(&self.window) else {
            return Err(egl_error(
                "no OHOS native window available at resume".to_owned(),
            ));
        };
        let surface = self
            .egl
            .create_window_surface(native_window)
            .map_err(egl_error)?;
        self.egl.make_current(&surface).map_err(egl_error)?;
        self.surface = Some(surface);
        log::debug!("OHOS eframe: EGL window surface recreated");
        Ok(())
    }

    fn run_ui_and_paint(
        &mut self,
        event_loop: &ActiveEventLoop,
        mode: PassMode,
    ) -> Result<EventResult> {
        profiling::function_scope!();
        profiling::finish_frame!();

        let Some(surface) = self.surface else {
            // Suspended (surface destroyed): nothing to draw.
            return Ok(EventResult::Wait);
        };

        let screen_size_in_pixels: [u32; 2] = self.window.inner_size().into();
        if screen_size_in_pixels[0] == 0 || screen_size_in_pixels[1] == 0 {
            return Ok(EventResult::Wait);
        }

        self.egl.make_current(&surface).map_err(egl_error)?;

        let mut frame_timer = crate::stopwatch::Stopwatch::new();
        frame_timer.start();

        egui_winit::update_viewport_info(
            &mut self.viewport_info,
            &self.integration.egui_ctx,
            &self.window,
            false,
        );

        let mut raw_input = self.egui_winit.take_egui_input(&self.window);

        self.integration.pre_update();

        raw_input.time = Some(self.integration.beginning.elapsed().as_secs_f64());
        raw_input.viewports = std::iter::once((ViewportId::ROOT, self.viewport_info.clone()))
            .collect();

        let show_ui = mode == PassMode::Full;

        if !show_ui {
            // Nothing will be shown, so we run no egui pass at all; the app
            // logic keeps ticking, so it can e.g. ask to be shown again.
            let egui::LogicOutput {
                platform_output,
                viewport_commands,
            } = self
                .integration
                .update_logic_only(self.app.as_mut(), raw_input);

            self.viewport_info.events.clear(); // they should have been processed
            self.egui_winit.handle_platform_output_with_event_loop(
                &self.window,
                event_loop,
                platform_output,
            );

            // Single viewport: apply the root viewport's commands, drop the rest.
            let root_commands = viewport_commands
                .get(&ViewportId::ROOT)
                .map(|commands| commands.clone())
                .unwrap_or_default();
            egui_winit::process_viewport_commands(
                &self.integration.egui_ctx,
                &mut self.viewport_info,
                root_commands,
                &self.window,
                &mut self.egui_winit,
                &mut self.actions_requested,
            );

            self.integration
                .report_frame_time(frame_timer.total_time_sec());
            return Ok(EventResult::Wait);
        }

        // HACK: In order to get the right clear_color, the system theme needs
        // to be set, which usually only happens in the `update` call. So we
        // call `Options::begin_pass` early. See `glow_integration`.
        self.integration
            .egui_ctx
            .options_mut(|opt| opt.begin_pass(&raw_input));
        let clear_color = self
            .app
            .clear_color(&self.integration.egui_ctx.global_style().visuals);

        // Clear before we call update, so users can paint between clear-color
        // and egui windows:
        self.painter.clear(screen_size_in_pixels, clear_color);

        // ------------------------------------------------------------
        // The update function, which could create immediate viewports,
        // so make sure we don't hold any borrows here required by the
        // immediate viewports render.

        let full_output = self.integration.update(self.app.as_mut(), None, raw_input);

        // ------------------------------------------------------------

        let egui::FullOutput {
            platform_output,
            textures_delta,
            shapes,
            pixels_per_point,
            viewport_output,
        } = full_output;
        self.pending_deltas.append(textures_delta);

        self.viewport_info.events.clear(); // they should have been processed
        self.egui_winit.handle_platform_output_with_event_loop(
            &self.window,
            event_loop,
            platform_output,
        );

        // Single viewport: apply the root viewport's commands, drop the rest.
        let root_commands = viewport_output
            .get(&ViewportId::ROOT)
            .map(|output| output.commands.clone())
            .unwrap_or_default();
        egui_winit::process_viewport_commands(
            &self.integration.egui_ctx,
            &mut self.viewport_info,
            root_commands,
            &self.window,
            &mut self.egui_winit,
            &mut self.actions_requested,
        );

        let clipped_primitives = self
            .integration
            .egui_ctx
            .tessellate(shapes, pixels_per_point);

        let screen_size_in_pixels: [u32; 2] = self.window.inner_size().into();
        self.painter.paint_and_update_textures(
            screen_size_in_pixels,
            pixels_per_point,
            &clipped_primitives,
            &mut self.pending_deltas,
        );

        {
            let mut screenshot_callbacks = Vec::new();
            for action in self.actions_requested.drain(..) {
                match action {
                    ActionRequested::Screenshot(callback) => {
                        screenshot_callbacks.push(callback);
                    }
                    ActionRequested::PaintWhileHidden => {
                        // Painting this frame is all it asked for.
                    }
                    ActionRequested::Cut => {
                        self.egui_winit.request_cut(&self.window);
                    }
                    ActionRequested::Copy => {
                        self.egui_winit.request_copy(&self.window);
                    }
                    ActionRequested::Paste => {
                        self.egui_winit.request_paste(&self.window);
                    }
                }
            }

            if !screenshot_callbacks.is_empty() {
                let screenshot = Arc::new(self.painter.read_screen_rgba(screen_size_in_pixels));
                for callback in screenshot_callbacks {
                    callback.complete(Arc::clone(&screenshot));
                }
            }

            self.integration.post_rendering(&self.window);
        }

        {
            // vsync - don't count as frame-time:
            frame_timer.pause();
            profiling::scope!("swap_buffers");
            self.window.pre_present_notify();
            self.egl.swap_buffers(&surface).map_err(egl_error)?;
            frame_timer.resume();
        }

        self.integration
            .report_frame_time(frame_timer.total_time_sec()); // don't count auto-save time as part of regular frame time

        self.integration
            .maybe_autosave(self.app.as_mut(), Some(&self.window));

        if self.integration.should_close() {
            Ok(EventResult::CloseRequested)
        } else {
            Ok(EventResult::Wait)
        }
    }
}

impl Drop for OhosRunning<'_> {
    fn drop(&mut self) {
        // Avoid debug panic when dropping unapplied deltas on teardown
        self.pending_deltas.clear();

        // Only destroy the painter's GL objects while a surface (and thus a
        // current EGL context) exists: after a suspend destroyed the surface
        // there is no current context, and GL calls would be invalid.
        if self.surface.is_some() {
            self.painter.destroy();
        }
        self.destroy_surface();
    }
}

// ----------------------------------------------------------------------------

impl WinitApp for OhosGlowWinitApp<'_> {
    fn egui_ctx(&self) -> Option<&egui::Context> {
        self.running.as_ref().map(|r| &r.integration.egui_ctx)
    }

    fn window(&self, _window_id: WindowId) -> Option<Arc<Window>> {
        // There is only one window on OHOS; ignore the window id.
        self.running.as_ref().map(|r| r.window.clone())
    }

    fn window_id_from_viewport_id(&self, id: ViewportId) -> Option<WindowId> {
        if id == ViewportId::ROOT {
            self.running.as_ref().map(|r| r.window_id)
        } else {
            None
        }
    }

    fn save(&mut self) {
        log::debug!("OHOS eframe: WinitApp::save called");
        if let Some(running) = self.running.as_mut() {
            profiling::function_scope!();
            running
                .integration
                .save(running.app.as_mut(), Some(&running.window));
        }
    }

    fn save_and_destroy(&mut self) {
        if let Some(mut running) = self.running.take() {
            profiling::function_scope!();

            running.integration.egui_ctx.on_exit();
            running
                .integration
                .save(running.app.as_mut(), Some(&running.window));
            running.app.on_exit(Some(running.painter.gl()));
            // The EGL surface and the painter's GL objects are released by
            // `OhosRunning::drop`.
        }
    }

    fn run_ui_and_paint(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        mode: PassMode,
    ) -> Result<EventResult> {
        // There is only one window on OHOS; ignore the window id.
        if let Some(running) = &mut self.running {
            running.run_ui_and_paint(event_loop, mode)
        } else {
            Ok(EventResult::Wait)
        }
    }

    fn suspended(&mut self, _: &ActiveEventLoop) -> crate::Result<EventResult> {
        log::debug!("OHOS eframe: Event::Suspended - dropping the EGL surface");
        if let Some(running) = self.running.as_mut() {
            running.destroy_surface();
        }
        Ok(EventResult::Save)
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) -> crate::Result<EventResult> {
        log::debug!("OHOS eframe: Event::Resumed");

        // First resume event: create our root window etc.
        if self.running.is_none() {
            self.init_run_state(event_loop)?;
        }

        if let Some(running) = &mut self.running {
            // Not the first resume event: recreate the EGL surface if the
            // previous suspend cycle destroyed it.
            if running.surface.is_none() {
                running.recreate_surface()?;
            }
            return Ok(EventResult::RepaintNow(running.window_id));
        }

        Ok(EventResult::Wait)
    }

    fn device_event(
        &mut self,
        _: &ActiveEventLoop,
        _: winit::event::DeviceId,
        _: winit::event::DeviceEvent,
    ) -> crate::Result<EventResult> {
        Ok(EventResult::Wait)
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: winit::event::WindowEvent,
    ) -> Result<EventResult> {
        if let Some(running) = &mut self.running {
            let response = running.integration.on_window_event(
                &running.window,
                &mut running.egui_winit,
                &event,
            );

            Ok(match &event {
                winit::event::WindowEvent::Resized(_) => {
                    // The EGL window surface follows the native window size;
                    // repaint at the new size.
                    EventResult::RepaintNow(window_id)
                }
                winit::event::WindowEvent::CloseRequested => EventResult::CloseRequested,
                _ if response.repaint => EventResult::RepaintNow(window_id),
                _ => EventResult::Wait,
            })
        } else {
            Ok(EventResult::Exit)
        }
    }

    #[cfg(feature = "accesskit")]
    fn on_accesskit_event(&mut self, _event: accesskit_winit::Event) -> crate::Result<EventResult> {
        // The OHOS backend has no AccessKit integration; events never arrive.
        Ok(EventResult::Wait)
    }
}

// ----------------------------------------------------------------------------

/// Extract the OHOS native window pointer behind a winit `Window`.
fn native_window_ptr(window: &Window) -> Option<*mut c_void> {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};

    match window.window_handle() {
        Ok(handle) => match handle.as_raw() {
            RawWindowHandle::OhosNdk(ohos) => Some(ohos.native_window.as_ptr()),
            other => {
                log::error!("OHOS eframe: unexpected raw window handle: {other:?}");
                None
            }
        },
        Err(err) => {
            log::warn!("OHOS eframe: window handle unavailable: {err}");
            None
        }
    }
}

fn egl_error(message: String) -> crate::Error {
    crate::Error::OpenGL(egui_glow::PainterError::from(message))
}
