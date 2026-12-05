use core::{
    alloc::{GlobalAlloc, Layout},
    ptr::null_mut,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

const HEAP_SIZE: usize = if cfg!(all(model_gemma, feature = "chat-console")) {
    if cfg!(feature = "gemma4-backend") {
        64
    } else {
        32
    }
} else if cfg!(model_gemma) {
    8
} else if cfg!(feature = "chat-console") {
    13
} else {
    1
} * 1024
    * 1024;

#[repr(align(4096))]
struct Heap([u8; HEAP_SIZE]);

static mut HEAP: Heap = Heap([0; HEAP_SIZE]);

struct Bump(AtomicUsize);

#[global_allocator]
static ALLOCATOR: Bump = Bump(AtomicUsize::new(HEAP_SIZE));

#[cfg(all(model_gemma, feature = "chat-console"))]
pub fn used() -> usize {
    ALLOCATOR.0.load(Relaxed)
}

pub fn init() {
    ALLOCATOR.0.store(0, Relaxed);
}

// The owned static region has no other readers or writers. Each successful
// reservation advances the cursor to the end of a nonoverlapping allocation.
unsafe impl GlobalAlloc for Bump {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let base = unsafe { &raw mut HEAP.0 }.cast::<u8>();
        let align = layout.align();
        let end_at = |cursor: usize| {
            let address = base.addr().checked_add(cursor)?;
            let start = address.checked_add(align - 1)? & !(align - 1);
            let end = (start - base.addr()).checked_add(layout.size())?;
            (end <= HEAP_SIZE).then_some(end)
        };
        match self.0.fetch_update(Relaxed, Relaxed, end_at) {
            Ok(cursor) => {
                let end = end_at(cursor).unwrap();
                unsafe { base.add(end - layout.size()) }
            }
            Err(_) => null_mut(),
        }
    }

    unsafe fn dealloc(&self, _: *mut u8, _: Layout) {
        // A single inference session lives until halt.
    }
}
