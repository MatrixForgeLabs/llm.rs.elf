.section .text.gemma_dot_i32,"ax",@progbits
.global gemma_dot_i32
.type gemma_dot_i32, @function
# int weights, float input, length (a nonzero multiple of four),
# scale bits, offset bits. Returns float result bits in eax.
gemma_dot_i32:
    movd xmm4, ecx
    shufps xmm4, xmm4, 0
    movd xmm5, r8d
    shufps xmm5, xmm5, 0
    xorps xmm0, xmm0
1:
    movdqu xmm1, [rdi]
    cvtdq2ps xmm1, xmm1
    mulps xmm1, xmm4
    subps xmm1, xmm5
    movups xmm2, [rsi]
    mulps xmm1, xmm2
    addps xmm0, xmm1
    add rdi, 16
    add rsi, 16
    sub rdx, 4
    jnz 1b
    movaps xmm1, xmm0
    movhlps xmm1, xmm0
    addps xmm0, xmm1
    movaps xmm1, xmm0
    shufps xmm1, xmm1, 0x55
    addss xmm0, xmm1
    movd eax, xmm0
    ret
.size gemma_dot_i32, .-gemma_dot_i32

# Packed row, FP32 input, block count. Returns FP32 bits.
.global gemma_dot_q4_row
.type gemma_dot_q4_row, @function
gemma_dot_q4_row:
    pxor xmm0, xmm0
    pxor xmm7, xmm7
    mov eax, 0x0f0f0f0f
    movd xmm6, eax
    pshufd xmm6, xmm6, 0
    mov eax, 0x00080008
    movd xmm5, eax
    pshufd xmm5, xmm5, 0
.Lq4_block:
    movzx eax, word ptr [rdi]
    mov ecx, eax
    and ecx, 0x8000
    shl ecx, 16
    and eax, 0x7fff
    cmp eax, 0x400
    jb .Lq4_subnormal
    cmp eax, 0x7c00
    jae .Lq4_special
    shl eax, 13
    add eax, 0x38000000
    jmp .Lq4_scale_bits
.Lq4_special:
    shl eax, 13
    add eax, 0x70000000
.Lq4_scale_bits:
    or eax, ecx
    movd xmm4, eax
    jmp .Lq4_unpack
.Lq4_subnormal:
    cvtsi2ss xmm4, eax
    or ecx, 0x33800000
    movd xmm1, ecx
    mulss xmm4, xmm1
.Lq4_unpack:
    shufps xmm4, xmm4, 0
    movdqu xmm3, [rdi + 2]
    movdqa xmm2, xmm3
    pand xmm2, xmm6
    psrlw xmm3, 4
    pand xmm3, xmm6

.macro nibble_group source, unpack, offset
    movdqa xmm1, \source
    \unpack xmm1, xmm7
    psubw xmm1, xmm5
    movdqa xmm8, xmm1
    punpcklwd xmm1, xmm1
    punpckhwd xmm8, xmm8
    psrad xmm1, 16
    psrad xmm8, 16
    cvtdq2ps xmm1, xmm1
    cvtdq2ps xmm8, xmm8
    mulps xmm1, xmm4
    mulps xmm8, xmm4
    movups xmm9, [rsi + \offset]
    movups xmm10, [rsi + \offset + 16]
    mulps xmm1, xmm9
    mulps xmm8, xmm10
    addps xmm0, xmm1
    addps xmm0, xmm8
.endm
    nibble_group xmm2, punpcklbw, 0
    nibble_group xmm2, punpckhbw, 32
    nibble_group xmm3, punpcklbw, 64
    nibble_group xmm3, punpckhbw, 96
    add rdi, 18
    add rsi, 128
    dec rdx
    jnz .Lq4_block
    jmp .Lrow_finish
.size gemma_dot_q4_row, .-gemma_dot_q4_row

# BF16 row, FP32 input, count in groups of four.
.global gemma_dot_bf16_row
.type gemma_dot_bf16_row, @function
gemma_dot_bf16_row:
    pxor xmm0, xmm0
    pxor xmm2, xmm2
.Lbf16_group:
    movq xmm1, [rdi]
    punpcklwd xmm2, xmm1
    movups xmm3, [rsi]
    mulps xmm2, xmm3
    addps xmm0, xmm2
    pxor xmm2, xmm2
    add rdi, 8
    add rsi, 16
    dec rdx
    jnz .Lbf16_group
.Lrow_finish:
    movhlps xmm1, xmm0
    addps xmm0, xmm1
    pshufd xmm1, xmm0, 0x55
    addss xmm0, xmm1
    movd eax, xmm0
    ret
.size gemma_dot_bf16_row, .-gemma_dot_bf16_row

# Q5 high-bit word and packed nibbles, FP32 input, FP32 scale bits.
.global gemma_dot_q5_block
.type gemma_dot_q5_block, @function
gemma_dot_q5_block:
    pxor xmm0, xmm0
    pxor xmm7, xmm7
    movd xmm4, edx
    shufps xmm4, xmm4, 0
    mov eax, 0x0f0f0f0f
    movd xmm6, eax
    pshufd xmm6, xmm6, 0
    mov eax, 0x00100010
    movd xmm5, eax
    pshufd xmm5, xmm5, 0

    movd xmm11, dword ptr [rdi]
    punpcklbw xmm11, xmm11
    punpcklwd xmm11, xmm11
    movdqa xmm12, xmm11
    punpckldq xmm11, xmm11
    punpckhdq xmm12, xmm12
    movabs rax, 0x8040201008040201
    movq xmm10, rax
    punpcklqdq xmm10, xmm10
    pand xmm11, xmm10
    pand xmm12, xmm10
    pcmpeqb xmm11, xmm7
    pcmpeqb xmm12, xmm7
    mov eax, 0x10101010
    movd xmm13, eax
    pshufd xmm13, xmm13, 0
    pandn xmm11, xmm13
    pandn xmm12, xmm13

    movdqu xmm3, [rdi + 4]
    movdqa xmm2, xmm3
    pand xmm2, xmm6
    psrlw xmm3, 4
    pand xmm3, xmm6
    por xmm2, xmm11
    por xmm3, xmm12
    nibble_group xmm2, punpcklbw, 0
    nibble_group xmm2, punpckhbw, 32
    nibble_group xmm3, punpcklbw, 64
    nibble_group xmm3, punpckhbw, 96
    jmp .Lrow_finish
.size gemma_dot_q5_block, .-gemma_dot_q5_block
