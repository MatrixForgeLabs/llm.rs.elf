//! Early graphical console for QEMU standard VGA and a translated PS/2 keyboard.

use bare_metal_llm_kernel::{
    chat::{Chat, Event, Finish, REPLY_TOKENS},
    zappm::{Error, Model},
};
use core::{arch::asm, fmt::Write, hint::spin_loop};
use font8x8::legacy::BASIC_LEGACY;

use crate::platform::Serial;

const WIDTH: usize = 960;
const HEIGHT: usize = 600;
const PAPER: u32 = 0x101419;
const PANEL: u32 = 0x1a222c;
const RULE: u32 = 0x344150;
const TEXT: u32 = 0xeaf0f6;
const MUTED: u32 = 0xaab8c6;
const ACCENT: u32 = 0x84e1c1;
const LINE: usize = 48;

struct Framebuffer {
    base: *mut u32,
}

fn pci(device: u32, register: u32) -> u32 {
    let address = (1 << 31) | (device << 11) | register;
    let value;
    // PCI mechanism 1, bus 0, function 0.
    unsafe {
        asm!("out dx, eax", in("dx") 0xcf8_u16, in("eax") address, options(nostack, nomem));
        asm!("in eax, dx", in("dx") 0xcfc_u16, out("eax") value, options(nostack, nomem));
    }
    value
}

fn vbe(index: u16, value: u16) {
    // QEMU standard VGA exposes the Bochs display interface at these ports.
    unsafe {
        asm!("out dx, ax", in("dx") 0x1ce_u16, in("ax") index, options(nostack, nomem));
        asm!("out dx, ax", in("dx") 0x1cf_u16, in("ax") value, options(nostack, nomem));
    }
}

impl Framebuffer {
    fn init() -> Option<Self> {
        let device = (0..32).find(|&device| pci(device, 0) == 0x1111_1234)?;
        let bar = pci(device, 0x10);
        let address = (bar & !0xf) as usize;
        // Accept the QEMU 32-bit memory BAR in the PCI MMIO aperture.
        if bar & 0x7 != 0
            || address < 0xc000_0000
            || address + WIDTH * HEIGHT * 4 > 1 << 32
            || pci(device, 4) & 2 == 0
        {
            return None;
        }
        vbe(4, 0);
        vbe(1, WIDTH as u16);
        vbe(2, HEIGHT as u16);
        vbe(3, 32);
        vbe(4, 0x41);
        vbe(6, WIDTH as u16);
        vbe(8, 0);
        vbe(9, 0);
        Some(Self {
            base: address as *mut u32,
        })
    }

    fn rect(&mut self, x: usize, y: usize, width: usize, height: usize, color: u32) {
        let right = x.saturating_add(width).min(WIDTH);
        for row in y..y.saturating_add(height).min(HEIGHT) {
            for col in x..right {
                // Clip once per rectangle. The PCI framebuffer requires volatile writes.
                unsafe { self.base.add(row * WIDTH + col).write_volatile(color) }
            }
        }
    }

    fn text(&mut self, x: usize, y: usize, text: &[u8], scale: usize, color: u32) {
        for (i, &character) in text.iter().enumerate() {
            let glyph = BASIC_LEGACY[usize::from(character.min(127))];
            for (row, bits) in glyph.into_iter().enumerate() {
                for col in 0..8 {
                    if bits & (1 << col) != 0 {
                        self.rect(
                            x + (i * 8 + col) * scale,
                            y + row * scale,
                            scale,
                            scale,
                            color,
                        );
                    }
                }
            }
        }
    }

    fn layout(&mut self) {
        self.rect(0, 74, WIDTH, HEIGHT - 74, PAPER);
        self.rect(0, 0, WIDTH, 73, PANEL);
        self.rect(0, 73, WIDTH, 1, RULE);
        self.text(72, 23, b"Kernel Chat", 3, TEXT);
        self.text(773, 28, b"Preview", 2, ACCENT);
        self.text(72, 118, b"New conversation", 3, TEXT);
        self.text(72, 159, b"Type a message and press Enter.", 2, MUTED);
        self.rect(72, 404, 816, 136, RULE);
        self.rect(73, 405, 814, 134, PANEL);
    }

    fn composer(&mut self, draft: &[u8]) {
        self.rect(88, 418, 784, 105, PANEL);
        self.rect(72, 404, 816, 1, RULE);
        if draft.is_empty() {
            self.text(96, 427, b"Type a message", 2, MUTED);
        }
        for (row, line) in draft.chunks(LINE).enumerate() {
            self.text(96, 427 + row * 24, line, 2, TEXT);
        }
        let (row, column) = (draft.len() / LINE, draft.len() % LINE);
        self.rect(96 + column * 16, 445 + row * 24, 10, 2, ACCENT);
        self.rect(72, 551, 816, 24, PAPER);
        self.status(b"Enter sends   F2 self-test   F3 new chat");
    }

    fn status(&mut self, text: &[u8]) {
        self.rect(72, 551, 816, 24, PAPER);
        self.text(72, 555, text, 2, MUTED);
    }

    fn turn(&mut self, message: &[u8]) {
        self.rect(72, 100, 816, 296, PAPER);
        self.rect(96, 101, 792, 88, PANEL);
        self.text(832, 106, b"You", 2, ACCENT);
        for (i, row) in message.chunks(LINE).enumerate() {
            self.text(872 - row.len() * 16, 125 + i * 19, row, 2, TEXT);
        }
        self.text(72, 202, b"Assistant", 2, ACCENT);
    }

    fn response(&mut self, reply: &Reply) {
        self.rect(72, 228, 816, 156, PAPER);
        for (i, row) in reply.rows.iter().enumerate() {
            self.text(72, 228 + i * 24, row, 2, TEXT);
        }
    }
}

struct Reply {
    rows: [[u8; LINE]; 6],
    row: usize,
    col: usize,
}

impl Reply {
    fn push(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            if byte == b'\r' {
                continue;
            }
            if self.col == LINE || byte == b'\n' {
                self.col = 0;
                if self.row + 1 == self.rows.len() {
                    self.rows.copy_within(1.., 0);
                    self.rows[self.row].fill(b' ');
                } else {
                    self.row += 1;
                }
            }
            if byte != b'\n' {
                self.rows[self.row][self.col] = if byte.is_ascii_graphic() || byte == b' ' {
                    byte
                } else {
                    b'?'
                };
                self.col += 1;
            }
        }
    }
}

fn cancel_requested() -> bool {
    while input(0x64) & 1 != 0 {
        let status = input(0x64);
        let byte = input(0x60);
        if status & 0xe0 == 0 && byte == 1 {
            return true;
        }
    }
    false
}

fn submit(
    screen: &mut Framebuffer,
    serial: &mut Serial,
    chat: &mut Backend<'_, '_>,
    message: &str,
) -> Result<Finish, Error> {
    screen.turn(message.as_bytes());
    screen.status(b"Generating...   Esc cancels between tokens");
    let mut reply = Reply {
        rows: [[b' '; LINE]; 6],
        row: 0,
        col: 0,
    };
    let _ = writeln!(serial, "console chat started");
    let mut prefilling = false;
    chat.reply(message, |event| match event {
        Event::Poll => {
            if !prefilling {
                #[cfg(feature = "gemma-chat")]
                let _ = writeln!(
                    serial,
                    "console heap bytes {}",
                    crate::platform::alloc::used()
                );
                let _ = writeln!(serial, "console prefill started");
                prefilling = true;
            }
            !cancel_requested()
        }
        Event::Piece(id, bytes) => {
            let _ = writeln!(serial, "console chat token {id}");
            reply.push(bytes);
            screen.response(&reply);
            true
        }
    })
}

fn input(port: u16) -> u8 {
    let value;
    unsafe {
        asm!("in al, dx", in("dx") port, out("al") value, options(nostack, nomem));
    }
    value
}

fn key(code: u8, shift: bool) -> Option<u8> {
    let row: &[u8] = match (code, shift) {
        (2..=13, false) => b"1234567890-=",
        (2..=13, true) => b"!@#$%^&*()_+",
        (16..=27, false) => b"qwertyuiop[]",
        (16..=27, true) => b"QWERTYUIOP{}",
        (30..=41, false) => b"asdfghjkl;'\x60",
        (30..=41, true) => b"ASDFGHJKL:\"~",
        (43..=53, false) => b"\\zxcvbnm,./",
        (43..=53, true) => b"|ZXCVBNM<>?",
        (57, _) => return Some(b' '),
        _ => return None,
    };
    let start = match code {
        2..=13 => 2,
        16..=27 => 16,
        30..=41 => 30,
        _ => 43,
    };
    Some(row[usize::from(code - start)])
}

enum Backend<'m, 'w> {
    MiniCpm(Chat<'m, 'w>),
    #[cfg(feature = "gemma-chat")]
    Gemma(bare_metal_llm_kernel::gemma_chat::Chat<'w>),
}

impl Backend<'_, '_> {
    fn reset(&mut self) {
        match self {
            Self::MiniCpm(chat) => chat.reset(),
            #[cfg(feature = "gemma-chat")]
            Self::Gemma(_) => {}
        }
    }

    fn reply(
        &mut self,
        message: &str,
        event: impl FnMut(Event<'_>) -> bool,
    ) -> Result<Finish, Error> {
        match self {
            Self::MiniCpm(chat) => chat.reply(message, REPLY_TOKENS, event),
            #[cfg(feature = "gemma-chat")]
            Self::Gemma(chat) => chat.reply(message, event),
        }
    }
}

pub fn run(model: &Model<'_>, serial: &mut Serial, self_test: impl FnOnce(&mut Serial)) {
    run_with(serial, self_test, false, || {
        Chat::new(model).map(Backend::MiniCpm)
    });
}

#[cfg(feature = "gemma-chat")]
pub fn run_gemma(
    model: &bare_metal_llm_kernel::gguf::Model<'_>,
    serial: &mut Serial,
    self_test: impl FnOnce(&mut Serial),
) {
    use bare_metal_llm_kernel::gemma_chat::Chat;
    run_with(serial, self_test, true, || {
        Chat::new(model).map(Backend::Gemma)
    });
}

fn run_with<'m, 'w: 'm>(
    serial: &mut Serial,
    self_test: impl FnOnce(&mut Serial),
    single_turn: bool,
    init: impl FnOnce() -> Result<Backend<'m, 'w>, Error>,
) {
    let Some(mut screen) = Framebuffer::init() else {
        let _ = writeln!(serial, "console unavailable: QEMU standard VGA required");
        return;
    };
    let mut self_test = Some(self_test);
    let mut chat: Option<Backend<'m, 'w>> = None;
    let mut init = Some(init);
    let mut draft = [0; LINE * 3 - 1];
    let mut len = 0_usize;
    let mut shift = 0_u8;
    let mut extended = false;
    screen.layout();
    screen.composer(&[]);
    let _ = writeln!(serial, "console ready");
    loop {
        // Poll a firmware-configured translated PS/2 controller on the BSP.
        let status = input(0x64);
        if status & 1 == 0 {
            spin_loop();
            continue;
        }
        let code = input(0x60);
        if status & 0xe0 != 0 {
            continue;
        }
        if code == 0xe0 {
            extended = true;
            continue;
        }
        if core::mem::take(&mut extended) {
            continue;
        }
        match code {
            0x2a => shift |= 1,
            0x36 => shift |= 2,
            0xaa => shift &= !1,
            0xb6 => shift &= !2,
            1 => len = 0,
            14 => len = len.saturating_sub(1),
            60 => {
                if let Some(test) = self_test.take() {
                    screen.rect(72, 551, 816, 24, PAPER);
                    screen.text(72, 555, b"Running inference self-test...", 2, MUTED);
                    let _ = writeln!(serial, "console self-test requested");
                    test(serial);
                    screen.composer(&draft[..len]);
                    screen.rect(72, 551, 816, 24, PAPER);
                    screen.text(72, 555, b"Self-test finished. Results on serial.", 2, MUTED);
                }
                continue;
            }
            61 => {
                if let Some(chat) = chat.as_mut() {
                    chat.reset();
                }
                len = 0;
                screen.layout();
            }
            28 => {
                let message = core::str::from_utf8(&draft[..len]).unwrap();
                if message.trim().is_empty() {
                    continue;
                }
                if chat.is_none() {
                    let Some(init) = init.take() else {
                        screen.status(b"Chat unavailable. Draft kept.");
                        continue;
                    };
                    match init() {
                        Ok(session) => chat = Some(session),
                        Err(error) => {
                            screen.status(b"Chat unavailable. Draft kept.");
                            let _ = writeln!(
                                serial,
                                "console chat unavailable {error:?}, draft bytes {len}"
                            );
                            continue;
                        }
                    }
                }
                let result = submit(&mut screen, serial, chat.as_mut().unwrap(), message);
                let _ = writeln!(serial, "console chat finished {result:?}");
                shift = 0;
                extended = false;
                if matches!(result, Ok(Finish::End | Finish::Limit)) {
                    len = 0;
                }
                screen.composer(&draft[..len]);
                screen.status(match result {
                    Ok(Finish::End | Finish::Limit) if single_turn => {
                        b"Enter sends a new prompt   F3 clears"
                    }
                    Ok(Finish::End) => b"Enter sends a follow-up   F3 new chat",
                    Ok(Finish::Limit) => b"Reply limit reached   Enter sends a follow-up",
                    Ok(Finish::Cancelled) => b"Cancelled. Draft kept.",
                    Err(Error::Context) if single_turn => b"Context full. Shorten draft.",
                    Err(Error::Context) => b"Context full. Shorten draft or press F3.",
                    Err(_) => b"Inference failed. Draft kept.",
                });
                continue;
            }
            _ => {
                let Some(byte) = key(code, shift != 0) else {
                    continue;
                };
                if len == draft.len() {
                    continue;
                }
                draft[len] = byte;
                len += 1;
            }
        }
        screen.composer(&draft[..len]);
    }
}
