use core::{arch::asm, fmt, ops::Range, slice};

pub mod alloc;
pub mod exceptions;
mod paging;

const IDENTITY_END: usize = 1 << 33;
const COM1: u16 = 0x3f8;

pub struct Serial;

impl Serial {
    pub fn init() -> Self {
        out(COM1 + 1, 0);
        out(COM1 + 3, 0x80);
        out(COM1, 1);
        out(COM1 + 1, 0);
        out(COM1 + 3, 3);
        out(COM1 + 2, 0xc7);
        out(COM1 + 4, 0x0b);
        Self
    }

    fn byte(value: u8) {
        for _ in 0..100_000 {
            if input(COM1 + 5) & 0x20 != 0 {
                out(COM1, value);
                break;
            }
        }
    }
}

impl fmt::Write for Serial {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        for b in text.bytes() {
            if b == b'\n' {
                Self::byte(b'\r');
            }
            Self::byte(b);
        }
        Ok(())
    }
}

fn input(port: u16) -> u8 {
    let value;
    // Only used with COM1 while executing at CPL 0.
    unsafe {
        asm!("in al, dx", in("dx") port, out("al") value, options(nomem, nostack, preserves_flags));
    }
    value
}

fn out(port: u16, value: u8) {
    // Only used with COM1 while executing at CPL 0.
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") value, options(nomem, nostack, preserves_flags));
    }
}

pub fn ticks() -> u64 {
    let (low, high): (u32, u32);
    // A fence on each side keeps the read ordered with the measured work.
    unsafe {
        asm!("lfence", "rdtsc", "lfence", out("eax") low, out("edx") high, options(nostack, preserves_flags));
    }
    (u64::from(high) << 32) | u64::from(low)
}

unsafe extern "C" {
    static __kernel_start: u8;
    static __kernel_end: u8;
}

fn mapped(start: usize, len: usize) -> Result<Range<usize>, &'static str> {
    let end = start.checked_add(len).ok_or("address overflow")?;
    if start < 4096 || len == 0 || end > IDENTITY_END {
        return Err("outside bootstrap mapping");
    }
    Ok(start..end)
}

fn overlap(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

fn bytes_at(range: &Range<usize>) -> &[u8] {
    // Callers validate that the trusted bootloader supplied this physical
    // range in the identity mapping. The adapter never writes these bytes.
    unsafe { slice::from_raw_parts(range.start as *const u8, range.len()) }
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

pub fn boot_model(magic: u32, info: u32) -> Result<&'static [u8], &'static str> {
    if magic != 0x2badb002 {
        return Err("Multiboot magic");
    }
    let kernel = (&raw const __kernel_start).addr()..(&raw const __kernel_end).addr();
    let fields = mapped(info as usize, 52)?;
    if overlap(&fields, &kernel) {
        return Err("overlapping boot metadata");
    }
    let header = bytes_at(&fields);
    let flags = u32_at(header, 0);
    if flags & (1 << 3) == 0 || u32_at(header, 20) != 1 {
        return Err("expected one model module");
    }
    if flags & (1 << 6) == 0 {
        return Err("missing BIOS memory map");
    }
    let descriptors = mapped(u32_at(header, 24) as usize, 16)?;
    let map = mapped(u32_at(header, 48) as usize, u32_at(header, 44) as usize)?;
    if [&descriptors, &map]
        .into_iter()
        .any(|r| overlap(r, &kernel))
        || overlap(&fields, &descriptors)
        || overlap(&fields, &map)
        || overlap(&descriptors, &map)
    {
        return Err("overlapping boot metadata");
    }

    let module = bytes_at(&descriptors);
    let start = u32_at(module, 0) as usize;
    let end = u32_at(module, 4) as usize;
    let module = mapped(
        start,
        end.checked_sub(start).ok_or("reversed module range")?,
    )?;
    let pages = (start & !4095)..((end + 4095) & !4095);
    if pages.start < 0x100000
        || [&kernel, &fields, &descriptors, &map]
            .into_iter()
            .any(|r| overlap(r, &pages))
    {
        return Err("overlapping model range");
    }
    let mut model = module;
    let mut external = None;
    if flags & (1 << 2) != 0 && nvdimm_requested(u32_at(header, 16), &kernel)? {
        let handoff = bytes_at(&model);
        if handoff.len() != 24 || &handoff[..8] != b"MFLPMEM1" || u64_at(handoff, 8) != 1 << 32 {
            return Err("invalid NVDIMM descriptor");
        }
        let size = match u64_at(handoff, 16) {
            2_684_620_800 => 2_684_620_800,
            #[cfg(feature = "gemma-smoke")]
            size @ (253_114_496 | 806_058_240 | 2_841_481_184) => size as usize,
            _ => return Err("invalid NVDIMM descriptor"),
        };
        model = mapped(1 << 32, size)?;
        external = Some(mapped(1 << 32, size.next_multiple_of(4096))?);
    }
    check_map(bytes_at(&map), &pages, &kernel, external.as_ref())?;
    paging::protect_model((model.start & !4095)..((model.end + 4095) & !4095));

    // The bootloader owns the module. The pinned QEMU launch contract owns the
    // separate NVDIMM range, which QEMU does not list in its Multiboot E820 map.
    Ok(unsafe { slice::from_raw_parts(model.start as *const u8, model.len()) })
}

fn nvdimm_requested(address: u32, kernel: &Range<usize>) -> Result<bool, &'static str> {
    let mut command = [0; 512];
    let range = mapped(address as usize, command.len())?;
    if overlap(&range, kernel) {
        return Err("overlapping command line");
    }
    for (i, byte) in command.iter_mut().enumerate() {
        // Multiboot guarantees a NUL terminated command line; copy only up to
        // that terminator and never read outside the checked bootstrap range.
        *byte = unsafe { ((range.start + i) as *const u8).read() };
        if *byte == 0 {
            return Ok(command[..i]
                .split(|b| b.is_ascii_whitespace())
                .any(|arg| arg == b"model=nvdimm"));
        }
    }
    Err("unterminated command line")
}

fn check_map(
    mut bytes: &[u8],
    model: &Range<usize>,
    kernel: &Range<usize>,
    external: Option<&Range<usize>>,
) -> Result<(), &'static str> {
    let (mut model_usable, mut kernel_usable) = (false, false);
    while !bytes.is_empty() {
        if bytes.len() < 24 {
            return Err("truncated memory map");
        }
        let record = (u32_at(bytes, 0) as usize)
            .checked_add(4)
            .ok_or("memory map size")?;
        if record < 24 || record > bytes.len() {
            return Err("invalid memory map record");
        }
        let start = u64_at(bytes, 4);
        let end = start
            .checked_add(u64_at(bytes, 12))
            .ok_or("memory map overflow")?;
        if external.is_some_and(|r| start < end && start < r.end as u64 && (r.start as u64) < end) {
            return Err("NVDIMM overlaps BIOS memory");
        }
        let usable = u32_at(bytes, 20) == 1;
        for (range, covered) in [(model, &mut model_usable), (kernel, &mut kernel_usable)] {
            let (lo, hi) = (range.start as u64, range.end as u64);
            if usable {
                *covered |= start <= lo && hi <= end;
            } else if start < end && start < hi && lo < end {
                return Err("reserved memory overlap");
            }
        }
        bytes = &bytes[record..];
    }
    if model_usable && kernel_usable {
        Ok(())
    } else {
        Err("missing usable RAM coverage")
    }
}
