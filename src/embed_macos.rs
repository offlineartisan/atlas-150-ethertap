//! Fixed-size VST3 NSView adapter. AppKit owns the timer and event loop.
#![allow(non_snake_case)]

use crate::{cocoa::GuiSurface, editor::Shared};
use std::{
    cell::RefCell,
    ffi::{CStr, c_void},
    rc::Rc,
    sync::Arc,
};
use vst3::{Class, ComWrapper, Steinberg::*};
const WIDTH: i32 = 752;
const HEIGHT: i32 = 346;

struct View {
    id: usize,
    shared: Arc<Shared>,
    surface: RefCell<Option<Rc<GuiSurface>>>,
}

impl Class for View {
    type Interfaces = (IPlugView,);
}

impl View {
    fn detach(&self) {
        // Release the borrow before initiating the native view teardown.
        let old = self.surface.take();
        drop(old);
    }
}

impl IPlugViewTrait for View {
    unsafe fn isPlatformTypeSupported(&self, platform: FIDString) -> tresult {
        if !platform.is_null() && unsafe { CStr::from_ptr(platform) } == c"NSView" {
            kResultTrue
        } else {
            kResultFalse
        }
    }
    unsafe fn setFrame(&self, frame: *mut IPlugFrame) -> tresult {
        // This fixed-size editor never calls resizeView(), so it doesn't
        // retain an IPlugFrame or depend on a host timer.
        if frame.is_null() {
            self.detach();
        }
        kResultOk
    }
    unsafe fn attached(&self, parent: *mut c_void, platform: FIDString) -> tresult {
        if parent.is_null()
            || self.surface.borrow().is_some()
            || unsafe { self.isPlatformTypeSupported(platform) } != kResultTrue
        {
            return kResultFalse;
        }
        let Ok(surface) = GuiSurface::create(parent, self.id, self.shared.clone()) else {
            return kResultFalse;
        };
        if !surface.show() {
            return kResultFalse;
        }
        self.surface.replace(Some(Rc::new(surface)));
        kResultOk
    }
    unsafe fn removed(&self) -> tresult {
        self.detach();
        kResultOk
    }
    unsafe fn onWheel(&self, distance: f32) -> tresult {
        let surface = self.surface.borrow().clone();
        if surface.is_some_and(|s| s.wheel(distance)) {
            kResultTrue
        } else {
            kResultFalse
        }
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
                right: WIDTH,
                bottom: HEIGHT,
            })
        };
        kResultOk
    }

    unsafe fn onSize(&self, rect: *mut ViewRect) -> tresult {
        let Some(r) = (unsafe { rect.as_ref() }) else {
            return kInvalidArgument;
        };
        if r.right.checked_sub(r.left) == Some(WIDTH) && r.bottom.checked_sub(r.top) == Some(HEIGHT)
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
        let (Some(right), Some(bottom)) = (r.left.checked_add(WIDTH), r.top.checked_add(HEIGHT))
        else {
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
        surface: RefCell::new(None),
    })
    .to_com_ptr::<IPlugView>()
    .unwrap()
    .into_raw()
}
