#![no_std]
#![no_main]

#[cfg(feature = "chat-console")]
mod console;
mod model;
mod platform;

use core::{
    arch::{asm, global_asm},
    fmt::Write,
    panic::PanicInfo,
};

use platform::{Serial, alloc, boot_model, exceptions, ticks};

global_asm!(include_str!("boot.S"));
#[cfg(model_gemma)]
global_asm!(include_str!("gemma-fp.S"));

#[unsafe(no_mangle)]
extern "C" fn kernel_main(magic: u32, info: u32) -> ! {
    let entry = ticks();
    let mut serial = Serial::init();
    exceptions::init();
    let _ = writeln!(serial, "P2 boot");
    let bytes = match boot_model(magic, info) {
        Ok(bytes) => bytes,
        Err(reason) => {
            let _ = writeln!(serial, "P2 error handoff {reason}");
            halt()
        }
    };
    alloc::init();
    match model::Model::load(bytes) {
        Ok(model) => model.run(entry, &mut serial),
        Err(error) => {
            let _ = writeln!(serial, "P2 error inference {error}");
        }
    }
    halt()
}

#[panic_handler]
fn panic(info: &PanicInfo<'_>) -> ! {
    let _ = writeln!(Serial, "P2 panic {info}");
    halt()
}

#[unsafe(no_mangle)]
extern "C" fn kernel_trap() -> ! {
    let _ = writeln!(Serial, "P2 exception");
    halt()
}

fn halt() -> ! {
    loop {
        // Interrupts remain masked in this single-core adapter.
        unsafe {
            asm!("hlt", options(nomem, nostack));
        }
    }
}
