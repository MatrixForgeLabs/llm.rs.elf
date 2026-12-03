use core::{arch::asm, mem::size_of};

#[repr(C)]
#[derive(Clone, Copy)]
struct Gate {
    offset_low: u16,
    selector: u16,
    ist: u8,
    attributes: u8,
    offset_middle: u16,
    offset_high: u32,
    reserved: u32,
}

const EMPTY: Gate = Gate {
    offset_low: 0,
    selector: 0,
    ist: 0,
    attributes: 0,
    offset_middle: 0,
    offset_high: 0,
    reserved: 0,
};
static mut IDT: [Gate; 256] = [EMPTY; 256];

unsafe extern "C" {
    fn trap_entry();
}

pub fn init() {
    let target = trap_entry as *const () as u64;
    let gate = Gate {
        offset_low: target as u16,
        selector: 8,
        ist: 0,
        attributes: 0x8e,
        offset_middle: (target >> 16) as u16,
        offset_high: (target >> 32) as u32,
        reserved: 0,
    };
    let base = (&raw mut IDT).cast::<Gate>();
    let mut idtr = [0; 10];
    idtr[..2].copy_from_slice(&((size_of::<[Gate; 256]>() - 1) as u16).to_le_bytes());
    idtr[2..].copy_from_slice(&(base.addr() as u64).to_le_bytes());
    // The BSP initializes its private IDT before guest code uses boot data.
    unsafe {
        for vector in 0..256 {
            base.add(vector).write(gate);
        }
        asm!("lidt [{}]", in(reg) idtr.as_ptr(), options(readonly, nostack, preserves_flags));
    }
}
