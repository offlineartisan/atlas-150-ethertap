//! A layer-backed Cocoa child view for Atlas CLAP and VST3 editors.
use crate::editor::{Panel, Shared};
use macos_ffi::*;
use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CStr, CString, c_char, c_void},
    ptr,
    rc::Rc,
    sync::{Arc, OnceLock, Weak},
};
const WIDTH: u32 = 752;
const HEIGHT: u32 = 346;
const STRIDE: usize = WIDTH as usize * 4;

type Id = *mut c_void;
type Handler = unsafe extern "C" fn(Id, Id, Id);
unsafe extern "C" {
    fn objc_allocateClassPair(base: Id, name: *const c_char, extra: usize) -> Id;
    fn objc_registerClassPair(cls: Id);
    fn class_addMethod(cls: Id, sel: Id, imp: Handler, types: *const c_char) -> bool;
}
// All AppKit resources stay on the main thread. A host can release its
// final COM reference on a worker. In that case the next timer tick reaps
// the attachment without ever taking the panel off the main thread.
thread_local! {
    static VIEWS: RefCell<HashMap<Id, Rc<Attachment>>> = RefCell::new(HashMap::new());
}
struct Attachment {
    owner: Weak<()>,
    state: RefCell<MacView>,
    timer: Id,
}
pub(crate) struct GuiSurface {
    view: Id,
    ticket: Arc<()>,
}
fn lookup(view: Id) -> Option<Rc<Attachment>> {
    VIEWS
        .try_with(|all| all.borrow().get(&view).cloned())
        .ok()
        .flatten()
}
fn detach(view: Id) {
    // Never keep the registry borrowed during AppKit calls.
    let old = VIEWS.try_with(|all| all.borrow_mut().remove(&view));
    drop(old);
}
unsafe extern "C" fn handle(view: Id, cmd: Id, event: Id) {
    // Pin the attachment through reentrant host callbacks, including when
    // beginEdit causes the DAW to close and immediately reopen the editor.
    let Some(attachment) = lookup(view) else {
        return;
    };
    if attachment.owner.strong_count() == 0 {
        detach(view);
        return;
    }
    let Ok(mut surface) = attachment.state.try_borrow_mut() else {
        return;
    };
    unsafe {
        let sel = |s: &CStr| sel_registerName(s.as_ptr());
        if cmd == sel(c"atlasRefresh:") {
            surface.pump();
            return;
        }
        let location: unsafe extern "C" fn(Id, Id) -> NSPoint =
            std::mem::transmute(objc_msgSend as *const ());
        let convert: unsafe extern "C" fn(Id, Id, NSPoint, Id) -> NSPoint =
            std::mem::transmute(objc_msgSend as *const ());
        let modifiers: unsafe extern "C" fn(Id, Id) -> usize =
            std::mem::transmute(objc_msgSend as *const ());
        let delta: unsafe extern "C" fn(Id, Id) -> f64 =
            std::mem::transmute(objc_msgSend as *const ());
        let pos = convert(
            view,
            sel(c"convertPoint:fromView:"),
            location(event, sel(c"locationInWindow")),
            ptr::null_mut(),
        );
        let shift = modifiers(event, sel(c"modifierFlags")) & (1 << 17) != 0;
        let kind = if cmd == sel(c"mouseDown:") {
            1
        } else if cmd == sel(c"mouseUp:") {
            2
        } else if cmd == sel(c"rightMouseDown:") {
            3
        } else if cmd == sel(c"scrollWheel:") {
            let d = delta(event, sel(c"scrollingDeltaY"));
            if d == 0. {
                return;
            }
            if d > 0. { 4 } else { 5 }
        } else {
            0
        };
        let x = pos.x as f32;
        let y = HEIGHT as f32 - pos.y as f32;
        surface.cursor = Some((x, y, shift));
        surface.panel.pointer(kind, x, y, shift);
        surface.draw(true);
    }
}
fn view_class() -> Id {
    static CLASS: OnceLock<usize> = OnceLock::new();
    *CLASS.get_or_init(|| unsafe {
        // A host may load many Atlas images. Do not share IMPs between
        // dylibs, including when a previously unloaded address is reused.
        let base = objc_getClass(c"NSView".as_ptr());
        if base.is_null() {
            return 0;
        }
        for nonce in 0..1024 {
            let name = CString::new(format!(
                "AtlasPanel_{:x}_{nonce}",
                handle as *const () as usize
            ))
            .unwrap();
            let class = objc_allocateClassPair(base, name.as_ptr(), 0);
            if class.is_null() {
                continue;
            }
            for method in [
                c"mouseDown:",
                c"mouseUp:",
                c"mouseDragged:",
                c"mouseMoved:",
                c"rightMouseDown:",
                c"scrollWheel:",
                c"atlasRefresh:",
            ] {
                if !class_addMethod(
                    class,
                    sel_registerName(method.as_ptr()),
                    handle,
                    c"v@:@".as_ptr(),
                ) {
                    return 0;
                }
            }
            objc_registerClassPair(class);
            return class as usize;
        }
        0
    }) as Id
}
impl GuiSurface {
    pub(crate) fn create(
        parent: Id,
        id: usize,
        shared: Arc<Shared>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if unsafe { pthread_main_np() } == 0 {
            return Err("Cocoa attachment requires the main thread".into());
        }
        let state = MacView::create(parent, id, shared)?;
        let view = state.view;
        // A host need not provide a timer or own a VST3 IRunLoop on macOS.
        let timer = unsafe {
            let schedule: unsafe extern "C" fn(Id, Id, f64, Id, Id, Id, bool) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            schedule(
                objc_getClass(c"NSTimer".as_ptr()),
                sel_registerName(
                    c"scheduledTimerWithTimeInterval:target:selector:userInfo:repeats:".as_ptr(),
                ),
                1. / 30.,
                view,
                sel_registerName(c"atlasRefresh:".as_ptr()),
                ptr::null_mut(),
                true,
            )
        };
        if timer.is_null() {
            return Err("Cocoa timer creation failed".into());
        }
        let ticket = Arc::new(());
        let attachment = Rc::new(Attachment {
            owner: Arc::downgrade(&ticket),
            state: RefCell::new(state),
            timer,
        });
        VIEWS.with(|all| all.borrow_mut().insert(view, attachment));
        Ok(Self { view, ticket })
    }
    fn with_state(&self, f: impl FnOnce(&mut MacView) -> bool) -> bool {
        let Some(attachment) = lookup(self.view) else {
            return false;
        };
        let Ok(mut state) = attachment.state.try_borrow_mut() else {
            return false;
        };
        f(&mut state)
    }
    pub(crate) fn show(&self) -> bool {
        self.with_state(MacView::show)
    }
    #[cfg(feature = "clap")]
    pub(crate) fn hide(&self) {
        self.with_state(|s| {
            s.hide();
            true
        });
    }
    #[cfg(feature = "clap")]
    pub(crate) fn pump(&self) {
        self.with_state(|s| {
            s.pump();
            true
        });
    }
    #[cfg(feature = "vst3")]
    pub(crate) fn wheel(&self, distance: f32) -> bool {
        if !distance.is_finite() || distance == 0. {
            return false;
        }
        self.with_state(|s| {
            let Some((x, y, shift)) = s.cursor else {
                return false;
            };
            s.panel
                .pointer(if distance > 0. { 4 } else { 5 }, x, y, shift);
            s.draw(true)
        })
    }
}
impl Drop for GuiSurface {
    fn drop(&mut self) {
        if lookup(self.view).is_some_and(|a| a.owner.as_ptr() == Arc::as_ptr(&self.ticket)) {
            detach(self.view);
        }
    }
}
impl Drop for Attachment {
    fn drop(&mut self) {
        unsafe {
            let invalidate: unsafe extern "C" fn(Id, Id) =
                std::mem::transmute(objc_msgSend as *const ());
            invalidate(self.timer, sel_registerName(c"invalidate".as_ptr()));
        }
    }
}
struct MacView {
    view: Id,
    panel: Panel,
    cursor: Option<(f32, f32, bool)>,
}

mod macos_ffi {
    use std::ffi::{c_char, c_void};

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct NSPoint {
        pub x: f64,
        pub y: f64,
    }
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct NSSize {
        pub width: f64,
        pub height: f64,
    }
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct NSRect {
        pub origin: NSPoint,
        pub size: NSSize,
    }

    unsafe extern "C" {
        pub fn pthread_main_np() -> i32;
    }
    #[link(name = "objc")]
    unsafe extern "C" {
        pub fn objc_getClass(name: *const c_char) -> *mut c_void;
        pub fn sel_registerName(name: *const c_char) -> *mut c_void;
        pub fn objc_msgSend();
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        pub fn CFDataCreate(allocator: *const c_void, data: *const u8, len: isize)
        -> *const c_void;
        pub fn CFRelease(data: *const c_void);
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        pub fn CGColorSpaceCreateDeviceRGB() -> *mut c_void;
        pub fn CGColorSpaceRelease(cs: *mut c_void);
        pub fn CGDataProviderCreateWithCFData(data: *const c_void) -> *mut c_void;
        pub fn CGDataProviderRelease(provider: *mut c_void);
        pub fn CGImageCreate(
            width: usize,
            height: usize,
            bits_per_component: usize,
            bits_per_pixel: usize,
            bytes_per_row: usize,
            space: *mut c_void,
            bitmap_info: u32,
            provider: *mut c_void,
            decode: *const f64,
            should_interpolate: bool,
            intent: i32,
        ) -> *mut c_void;
        pub fn CGImageRelease(image: *mut c_void);
    }

    #[link(name = "AppKit", kind = "framework")]
    unsafe extern "C" {}
}

impl MacView {
    fn create(
        parent: *mut c_void,
        id: usize,
        shared: Arc<Shared>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        use macos_ffi::*;
        if parent.is_null() {
            return Err("null Cocoa parent".into());
        }
        let panel = Panel::new(id, shared)?;
        unsafe {
            let cls = view_class();
            if cls.is_null() {
                return Err("Cocoa class registration failed".into());
            }
            let alloc: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                std::mem::transmute(objc_msgSend as *const ());
            let init_frame: unsafe extern "C" fn(*mut c_void, *mut c_void, NSRect) -> *mut c_void =
                std::mem::transmute(objc_msgSend as *const ());
            let set_bool: unsafe extern "C" fn(*mut c_void, *mut c_void, bool) =
                std::mem::transmute(objc_msgSend as *const ());
            let add_subview: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                std::mem::transmute(objc_msgSend as *const ());

            let view = alloc(cls, sel_registerName(c"alloc".as_ptr()));
            let frame = NSRect {
                origin: NSPoint { x: 0.0, y: 0.0 },
                size: NSSize {
                    width: WIDTH as f64,
                    height: HEIGHT as f64,
                },
            };
            let view = init_frame(view, sel_registerName(c"initWithFrame:".as_ptr()), frame);
            if view.is_null() {
                return Err("Cocoa view creation failed".into());
            }
            set_bool(view, sel_registerName(c"setWantsLayer:".as_ptr()), true);
            add_subview(parent, sel_registerName(c"addSubview:".as_ptr()), view);
            Ok(Self {
                view,
                panel,
                cursor: None,
            })
        }
    }

    fn show(&mut self) -> bool {
        use macos_ffi::*;
        unsafe {
            let set_bool: unsafe extern "C" fn(*mut c_void, *mut c_void, bool) =
                std::mem::transmute(objc_msgSend as *const ());
            set_bool(self.view, sel_registerName(c"setHidden:".as_ptr()), false);
        }
        self.draw(true)
    }

    #[cfg(feature = "clap")]
    fn hide(&mut self) {
        use macos_ffi::*;
        unsafe {
            let set_bool: unsafe extern "C" fn(*mut c_void, *mut c_void, bool) =
                std::mem::transmute(objc_msgSend as *const ());
            set_bool(self.view, sel_registerName(c"setHidden:".as_ptr()), true);
        }
    }

    fn draw(&mut self, force: bool) -> bool {
        use macos_ffi::*;
        let Some(bytes) = self.panel.frame(force) else {
            return true;
        };
        if bytes.len() != STRIDE * HEIGHT as usize {
            return false;
        }
        unsafe {
            let get_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                std::mem::transmute(objc_msgSend as *const ());
            let set_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                std::mem::transmute(objc_msgSend as *const ());
            let layer = get_ptr(self.view, sel_registerName(c"layer".as_ptr()));
            if layer.is_null() {
                return false;
            }
            let cs = CGColorSpaceCreateDeviceRGB();
            if cs.is_null() {
                return false;
            }
            // CALayer can retain a frame beyond the next render. Give the
            // provider immutable storage and release it with the last image.
            let data = CFDataCreate(ptr::null(), bytes.as_ptr(), bytes.len() as isize);
            if data.is_null() {
                CGColorSpaceRelease(cs);
                return false;
            }
            let provider = CGDataProviderCreateWithCFData(data);
            CFRelease(data);
            if provider.is_null() {
                CGColorSpaceRelease(cs);
                return false;
            }
            // kCGBitmapByteOrder32Little (2 << 12) | kCGImageAlphaPremultipliedFirst (2) = BGRA
            let bitmap_info = (2u32 << 12) | 2u32;
            let img = CGImageCreate(
                WIDTH as usize,
                HEIGHT as usize,
                8,
                32,
                STRIDE,
                cs,
                bitmap_info,
                provider,
                ptr::null(),
                false,
                0,
            );
            if !img.is_null() {
                set_ptr(layer, sel_registerName(c"setContents:".as_ptr()), img);
                CGImageRelease(img);
            }
            CGDataProviderRelease(provider);
            CGColorSpaceRelease(cs);
            !img.is_null()
        }
    }

    fn pump(&mut self) {
        self.draw(false);
    }
}

impl Drop for MacView {
    fn drop(&mut self) {
        use macos_ffi::*;
        if !self.view.is_null() {
            unsafe {
                let call0: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(objc_msgSend as *const ());
                call0(self.view, sel_registerName(c"removeFromSuperview".as_ptr()));
                call0(self.view, sel_registerName(c"release".as_ptr()));
            }
        }
    }
}
