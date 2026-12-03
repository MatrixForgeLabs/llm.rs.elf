.section .multiboot,"a"
.align 4
.long 0x1badb002, 3, -(0x1badb002 + 3)

.section .text.boot,"ax"
.code32
.global _start
_start:
    cli
    cld
    mov edi, eax
    mov esi, ebx
    mov esp, offset stack_top

    # Multiboot permits supported x86-64 machines to enter with paging off.
    mov eax, offset pdpt
    or eax, 3
    mov [pml4], eax
    mov eax, offset boot_pd
    or eax, 3
    xor ecx, ecx
1:
    mov [pdpt + ecx * 8], eax
    add eax, 4096
    inc ecx
    cmp ecx, 8
    jne 1b
    xor ecx, ecx
2:
    mov eax, ecx
    shl eax, 21
    or eax, 0x83
    mov [boot_pd + ecx * 8], eax
    mov eax, ecx
    shr eax, 11
    mov [boot_pd + ecx * 8 + 4], eax
    inc ecx
    cmp ecx, 4096
    jne 2b

    mov eax, cr4
    or eax, (1 << 5) | (1 << 9) | (1 << 10)
    mov cr4, eax
    mov eax, offset pml4
    mov cr3, eax
    mov ecx, 0xc0000080
    rdmsr
    or eax, 1 << 8
    wrmsr
    lgdt [gdtr]
    mov eax, cr0
    and eax, ~((1 << 2) | (1 << 3))
    or eax, (1 << 31) | (1 << 1) | (1 << 16)
    mov cr0, eax

    # Far jump with a 32-bit absolute target.
    .byte 0xea
    .long long_mode
    .word 8

.code64
long_mode:
    mov ax, 16
    mov ss, ax
    mov ds, ax
    mov es, ax
    xor eax, eax
    mov fs, ax
    mov gs, ax
    lea rsp, [rip + stack_top]
    fninit
    ldmxcsr [rip + mxcsr_default]
    call kernel_main
    ud2

.global trap_entry
trap_entry:
    cli
    cld
    lea rsp, [rip + trap_stack_top]
    call kernel_trap
    ud2

.section .rodata.boot,"a"
.align 8
gdt:
    .quad 0
    .quad 0x00209a0000000000
    .quad 0x0000920000000000
gdt_end:
gdtr:
    .word gdt_end - gdt - 1
    .long gdt
.align 4
mxcsr_default:
    .long 0x1f80

.section .bss.boot,"aw",@nobits
.align 4096
pml4: .skip 4096
pdpt: .skip 4096
.global boot_pd
boot_pd: .skip 32768
.align 16
stack: .skip 65536
stack_top:
trap_stack: .skip 8192
trap_stack_top:
