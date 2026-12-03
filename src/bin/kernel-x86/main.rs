#![no_std]
#![no_main]

#[cfg(feature = "chat-console")]
mod console;
mod platform;

use core::{
    arch::{asm, global_asm},
    fmt::Write,
    panic::PanicInfo,
};

use bare_metal_llm_kernel::{
    llama::{Session, greedy},
    zappm::{Error, Model},
};
use platform::{Serial, alloc, boot_model, exceptions, ticks};

global_asm!(include_str!("boot.S"));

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
    let model = match Model::parse(bytes) {
        Ok(model) => model,
        Err(error) => fail(error, &mut serial),
    };
    let config = model.config();
    let (prompt, steps): (&[usize], usize) = match (config.hidden, config.layers, config.vocab) {
        (2048, 42, 130560) => (&[0], 2),
        _ => (&[1, 3, 6], 6),
    };
    let mut session = match Session::new(&model, steps) {
        Ok(session) => session,
        Err(error) => fail(error, &mut serial),
    };
    let _ = writeln!(
        serial,
        "P2 model_ready_tsc_ticks {}",
        ticks().wrapping_sub(entry)
    );
    #[cfg(feature = "chat-console")]
    console::run(&model, &mut serial, |log| {
        self_test(&mut session, prompt, steps, ticks(), log)
    });
    #[cfg(not(feature = "chat-console"))]
    self_test(&mut session, prompt, steps, entry, &mut serial);
    halt()
}

fn fail(error: Error, serial: &mut Serial) -> ! {
    let _ = writeln!(serial, "P2 error inference {error:?}");
    halt()
}

fn self_test(
    session: &mut Session<'_, '_>,
    prompt: &[usize],
    steps: usize,
    entry: u64,
    serial: &mut Serial,
) {
    match run(session, prompt, steps, entry, serial) {
        Ok(()) => {
            let _ = writeln!(
                serial,
                "P2 elapsed_tsc_ticks {}",
                ticks().wrapping_sub(entry)
            );
            let _ = writeln!(serial, "P2 complete");
        }
        Err(error) => {
            let _ = writeln!(serial, "P2 error inference {error:?}");
        }
    }
}

fn run(
    session: &mut Session<'_, '_>,
    prompt: &[usize],
    steps: usize,
    entry: u64,
    log: &mut Serial,
) -> Result<(), Error> {
    let mut next = 0;
    for step in 0..steps {
        let input = prompt.get(step).copied().unwrap_or(next);
        next = greedy(session.step(input)?).ok_or(Error::Numeric)?;
        if step + 1 == prompt.len() {
            let _ = writeln!(
                log,
                "P2 first_token_tsc_ticks {}",
                ticks().wrapping_sub(entry)
            );
        }
        let _ = writeln!(log, "P2 token {step} {input} {next}");
    }
    Ok(())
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
