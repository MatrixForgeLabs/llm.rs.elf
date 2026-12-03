//! Protect the model's identity mapping while leaving adjacent RAM writable.

use core::{arch::asm, ops::Range};

const SMALL: usize = 4096;
const LARGE: usize = 2 * 1024 * 1024;
const PRESENT: u64 = 1;
const WRITABLE: u64 = 2;
const HUGE: u64 = 1 << 7;

unsafe extern "C" {
    static mut boot_pd: [u64; 4096];
}

#[repr(align(4096))]
struct EdgeTables([[u64; 512]; 2]);

static mut EDGE_TABLES: EdgeTables = EdgeTables([[0; 512]; 2]);

pub(super) fn protect_model(pages: Range<usize>) {
    let directory = (&raw mut boot_pd).cast::<u64>();
    let tables = (unsafe { &raw mut EDGE_TABLES.0 }).cast::<[u64; 512]>();
    let mut edges = 0;
    for index in pages.start / LARGE..=(pages.end - 1) / LARGE {
        let base = index * LARGE;
        // The loader handed us the exclusive BSP mapping. The directory and
        // edge tables are part of the reserved kernel image, outside the model.
        unsafe {
            if pages.start <= base && base + LARGE <= pages.end {
                directory
                    .add(index)
                    .write_volatile(base as u64 | PRESENT | HUGE);
            } else {
                let table = tables.add(edges).cast::<u64>();
                edges += 1;
                for i in 0..512 {
                    let page = base + i * SMALL;
                    let flags = if pages.contains(&page) {
                        PRESENT
                    } else {
                        PRESENT | WRITABLE
                    };
                    table.add(i).write_volatile(page as u64 | flags);
                }
                directory
                    .add(index)
                    .write_volatile(table.addr() as u64 | PRESENT | WRITABLE);
            }
        }
    }
    // Bootstrap enables CR0.WP. Reload CR3 to flush writable cached translations.
    unsafe {
        asm!("mov {temp}, cr3", "mov cr3, {temp}", temp = out(reg) _, options(nostack, preserves_flags));
    }
}
