//! Linux VST3 editor. Only the host's UI thread ever owns or drives a GEDK panel.
#![allow(non_snake_case)]

use crate::editor::{Panel, Shared};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::rc::Rc;
use std::sync::{Arc, Weak};
use std::thread::{self, ThreadId};
use vst3::Steinberg::Linux::*;
use vst3::Steinberg::*;
use vst3::{Class, ComPtr, ComRef, ComWrapper};
use x11rb::connection::Connection;
use x11rb::protocol::{Event, xproto::*};
use x11rb::rust_connection::RustConnection;
use x11rb::wrapper::ConnectionExt as _;

const WIDTH: u16 = 752;
const HEIGHT: u16 = 346;
const STRIDE: usize = WIDTH as usize * 4;
const POLL_MS: TimerInterval = 16;
type ResultX<T> = Result<T, Box<dyn std::error::Error>>;

struct Surface {
    conn: RustConnection,
    window: Window,
    gc: Gcontext,
    depth: u8,
    rows: usize,
    panel: Panel,
    cursor: Option<(f32, f32, bool)>,
}

impl Surface {
    fn new(parent: Window, id: usize, shared: Arc<Shared>) -> ResultX<Self> {
        let (conn, _) = x11rb::connect(None)?;
        let visual = conn.get_window_attributes(parent)?.reply()?.visual;
        // Inherit the actual host visual, including ARGB parents. GEDK supplies
        // little-endian BGRA. Never send those bytes as packed RGB or RGB565.
        let setup = conn.setup();
        let depth = setup
            .roots
            .iter()
            .flat_map(|s| &s.allowed_depths)
            .find(|d| {
                d.visuals.iter().any(|v| {
                    v.visual_id == visual
                        && v.class == VisualClass::TRUE_COLOR
                        && (v.red_mask, v.green_mask, v.blue_mask) == (0xff0000, 0xff00, 0xff)
                })
            })
            .ok_or("unsupported X11 visual")?
            .depth;
        if setup.image_byte_order != ImageOrder::LSB_FIRST
            || !matches!(depth, 24 | 32)
            || !setup
                .pixmap_formats
                .iter()
                .any(|f| f.depth == depth && f.bits_per_pixel == 32)
        {
            return Err("unsupported X11 pixel format".into());
        }
        // Use the core protocol limit even when BIG-REQUESTS is present. It is
        // measured in four-byte units and includes the 24-byte PutImage header.
        let rows = (usize::from(setup.maximum_request_length) * 4).saturating_sub(24) / STRIDE;
        if rows == 0 {
            return Err("X11 request too small for one row".into());
        }
        let window = conn.generate_id()?;
        let gc = conn.generate_id()?;
        let mask = EventMask::EXPOSURE
            | EventMask::STRUCTURE_NOTIFY
            | EventMask::POINTER_MOTION
            | EventMask::BUTTON_PRESS
            | EventMask::BUTTON_RELEASE;
        conn.create_window(
            depth,
            window,
            parent,
            0,
            0,
            WIDTH,
            HEIGHT,
            0,
            WindowClass::INPUT_OUTPUT,
            visual,
            &CreateWindowAux::new().event_mask(mask),
        )?
        .check()?;
        conn.create_gc(gc, window, &CreateGCAux::new())?.check()?;
        // XEmbed version 0, XEMBED_MAPPED. No top-level window or focus grab.
        let info = conn.intern_atom(false, b"_XEMBED_INFO")?.reply()?.atom;
        conn.change_property32(PropMode::REPLACE, window, info, info, &[0, 1])?
            .check()?;
        let panel = Panel::new(id, shared)?;
        Ok(Self {
            conn,
            window,
            gc,
            depth,
            rows,
            panel,
            cursor: None,
        })
    }

    fn show(&mut self) -> ResultX<()> {
        self.conn.map_window(self.window)?.check()?;
        self.draw(true)
    }

    fn draw(&mut self, force: bool) -> ResultX<()> {
        let Some(bytes) = self.panel.frame(force) else {
            return Ok(());
        };
        if bytes.len() != STRIDE * usize::from(HEIGHT) {
            return Err("wrong editor frame length".into());
        }
        for (i, band) in bytes.chunks(self.rows * STRIDE).enumerate() {
            self.conn.put_image(
                ImageFormat::Z_PIXMAP,
                self.window,
                self.gc,
                WIDTH,
                (band.len() / STRIDE) as u16,
                0,
                (i * self.rows) as i16,
                0,
                self.depth,
                band,
            )?;
        }
        self.conn.flush()?;
        Ok(())
    }

    fn poll(&mut self, active: &Cell<bool>) -> ResultX<()> {
        let mut expose = false;
        // Bound work per tick even if a client floods the window with events.
        for _ in 0..256 {
            let Some(event) = self.conn.poll_for_event()? else {
                break;
            };
            let (kind, x, y, state) = match event {
                Event::DestroyNotify(_) | Event::Error(_) => return Err("X11 child lost".into()),
                Event::Expose(_) => {
                    expose = true;
                    continue;
                }
                Event::MotionNotify(e) => (0, e.event_x, e.event_y, e.state),
                Event::ButtonPress(e) if matches!(e.detail, 1 | 3..=5) => {
                    (e.detail, e.event_x, e.event_y, e.state)
                }
                Event::ButtonRelease(e) if e.detail == 1 => (2, e.event_x, e.event_y, e.state),
                _ => continue,
            };
            let (x, y, shift) = (
                f32::from(x),
                f32::from(y),
                state.contains(KeyButMask::SHIFT),
            );
            self.cursor = Some((x, y, shift));
            self.panel.pointer(kind, x, y, shift);
            // A synchronous component-handler callback may have removed the view.
            if !active.get() {
                return Ok(());
            }
        }
        self.draw(expose)
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        // Synchronize teardown before returning the host's parent. Closing this
        // private connection also releases the GC and handles a lost parent.
        if let Ok(cookie) = self.conn.destroy_window(self.window) {
            let _ = cookie.check();
        }
    }
}

// The COM objects may outlive an attachment. Keep the !Send renderer local
// even if a host releases its last view reference from a different thread.
// A Weak retains the identity allocation, so its address cannot be recycled
// while an old timer is still callable.
thread_local! {
    static SESSIONS: RefCell<HashMap<*const (), Rc<Session>>> = RefCell::new(HashMap::new());
}

fn session(key: *const ()) -> Option<Rc<Session>> {
    SESSIONS
        .try_with(|all| all.borrow().get(&key).cloned())
        .ok()
        .flatten()
}

struct Session {
    host: Arc<ComPtr<IRunLoop>>,
    timer: ComWrapper<Timer>,
    active: Cell<bool>,
    surface: RefCell<Surface>,
}

impl Session {
    fn timer_ptr(&self) -> *mut ITimerHandler {
        self.timer.as_com_ref::<ITimerHandler>().unwrap().as_ptr()
    }

    fn start(self: &Rc<Self>) -> tresult {
        let key = self.timer.view.as_ptr();
        SESSIONS.with(|all| all.borrow_mut().insert(key, self.clone()));
        // No registry borrow or panel borrow across host calls. Some hosts
        // call onTimer synchronously or remove a view during registration.
        let registered = unsafe { self.host.registerTimer(self.timer_ptr(), POLL_MS) } == kResultOk;
        self.active.set(registered);
        if !registered
            || !session(key).is_some_and(|s| Rc::ptr_eq(&s, self))
            || self.surface.borrow_mut().show().is_err()
        {
            self.stop();
            return kResultFalse;
        }
        kResultOk
    }

    fn stop(&self) {
        let key = self.timer.view.as_ptr();
        SESSIONS.with(|all| {
            let mut all = all.borrow_mut();
            if all
                .get(&key)
                .is_some_and(|s| std::ptr::eq(s.as_ref(), self))
            {
                all.remove(&key);
            }
        });
        if self.active.replace(false) {
            unsafe { self.host.unregisterTimer(self.timer_ptr()) };
        }
    }
}

struct Timer {
    view: Weak<()>,
}

impl Class for Timer {
    type Interfaces = (ITimerHandler,);
}

impl ITimerHandlerTrait for Timer {
    unsafe fn onTimer(&self) {
        let Some(s) = session(self.view.as_ptr()) else {
            return;
        };
        if !s.active.get() || !std::ptr::eq(&*s.timer, self) {
            return;
        }
        if self.view.strong_count() == 0 {
            s.stop();
            return;
        }
        // Nested callbacks skip the busy panel. This local Rc pins both the
        // timer and the old panel through a reentrant removed()/reattached().
        let Ok(mut surface) = s.surface.try_borrow_mut() else {
            return;
        };
        if surface.poll(&s.active).is_err() {
            s.stop();
        }
    }
}

struct View {
    id: usize,
    shared: Arc<Shared>,
    owner: ThreadId,
    ticket: Arc<()>,
    host: RefCell<Option<Arc<ComPtr<IRunLoop>>>>,
}

impl Class for View {
    type Interfaces = (IPlugView,);
}

impl View {
    fn on_ui(&self) -> bool {
        self.owner == thread::current().id()
    }

    fn current(&self) -> Option<Rc<Session>> {
        session(Arc::as_ptr(&self.ticket))
    }

    fn detach(&self) {
        if let Some(s) = self.current() {
            s.stop()
        }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        self.detach();
    }
}

impl IPlugViewTrait for View {
    unsafe fn isPlatformTypeSupported(&self, platform: FIDString) -> tresult {
        if !platform.is_null() && unsafe { CStr::from_ptr(platform) } == c"X11EmbedWindowID" {
            kResultTrue
        } else {
            kResultFalse
        }
    }

    unsafe fn setFrame(&self, frame: *mut IPlugFrame) -> tresult {
        if !self.on_ui() {
            return kResultFalse;
        }
        let host = if let Some(frame) = unsafe { ComRef::from_raw(frame) } {
            let Some(host) = frame.cast::<IRunLoop>() else {
                return kResultFalse;
            };
            if let Some(s) = self.current() {
                return if host.as_ptr() == s.host.as_ptr() {
                    kResultOk
                } else {
                    kResultFalse
                };
            }
            Some(Arc::new(host))
        } else {
            None
        };
        let old = self.host.replace(host);
        if frame.is_null() {
            self.detach();
        }
        drop(old);
        kResultOk
    }

    unsafe fn attached(&self, parent: *mut c_void, platform: FIDString) -> tresult {
        if parent.is_null()
            || !self.on_ui()
            || self.current().is_some()
            || unsafe { self.isPlatformTypeSupported(platform) } != kResultTrue
        {
            return kResultFalse;
        }
        // X11EmbedWindowID carries the XID itself, never a pointer to one.
        let Ok(parent) = Window::try_from(parent as usize) else {
            return kInvalidArgument;
        };
        let Some(host) = self.host.borrow().clone() else {
            return kResultFalse;
        };
        let Ok(surface) = Surface::new(parent, self.id, self.shared.clone()) else {
            return kResultFalse;
        };
        Rc::new(Session {
            host,
            timer: ComWrapper::new(Timer {
                view: Arc::downgrade(&self.ticket),
            }),
            active: Cell::new(false),
            surface: RefCell::new(surface),
        })
        .start()
    }

    unsafe fn removed(&self) -> tresult {
        if !self.on_ui() {
            return kResultFalse;
        }
        self.detach();
        kResultOk
    }

    unsafe fn onWheel(&self, distance: f32) -> tresult {
        if !distance.is_finite() || distance == 0.0 {
            return kResultFalse;
        }
        let Some(s) = self.current() else {
            return kResultFalse;
        };
        let Ok(mut surface) = s.surface.try_borrow_mut() else {
            return kResultFalse;
        };
        let Some((x, y, shift)) = surface.cursor else {
            return kResultFalse;
        };
        surface
            .panel
            .pointer(if distance > 0.0 { 4 } else { 5 }, x, y, shift);
        kResultTrue
    }

    unsafe fn onKeyDown(&self, _: char16, _: int16, _: int16) -> tresult {
        kResultFalse
    }
    unsafe fn onKeyUp(&self, _: char16, _: int16, _: int16) -> tresult {
        kResultFalse
    }
    unsafe fn onFocus(&self, _: TBool) -> tresult {
        kResultOk
    }
    unsafe fn canResize(&self) -> tresult {
        kResultFalse
    }

    unsafe fn getSize(&self, rect: *mut ViewRect) -> tresult {
        if rect.is_null() {
            return kInvalidArgument;
        }
        unsafe {
            rect.write(ViewRect {
                left: 0,
                top: 0,
                right: WIDTH.into(),
                bottom: HEIGHT.into(),
            })
        };
        kResultOk
    }

    unsafe fn onSize(&self, rect: *mut ViewRect) -> tresult {
        let Some(r) = (unsafe { rect.as_ref() }) else {
            return kInvalidArgument;
        };
        if r.right.checked_sub(r.left) == Some(WIDTH.into())
            && r.bottom.checked_sub(r.top) == Some(HEIGHT.into())
        {
            kResultOk
        } else {
            kResultFalse
        }
    }

    unsafe fn checkSizeConstraint(&self, rect: *mut ViewRect) -> tresult {
        let Some(r) = (unsafe { rect.as_mut() }) else {
            return kInvalidArgument;
        };
        let (Some(right), Some(bottom)) = (
            r.left.checked_add(WIDTH.into()),
            r.top.checked_add(HEIGHT.into()),
        ) else {
            return kInvalidArgument;
        };
        r.right = right;
        r.bottom = bottom;
        kResultTrue
    }
}

pub(crate) fn create(name: FIDString, id: usize, shared: Arc<Shared>) -> *mut IPlugView {
    // createView supplies a borrowed, nul-terminated VST3 view name.
    if name.is_null() || unsafe { CStr::from_ptr(name) } != c"editor" {
        return std::ptr::null_mut();
    }
    ComWrapper::new(View {
        id,
        shared,
        owner: thread::current().id(),
        ticket: Arc::new(()),
        host: RefCell::new(None),
    })
    .to_com_ptr::<IPlugView>()
    .unwrap()
    .into_raw()
}
