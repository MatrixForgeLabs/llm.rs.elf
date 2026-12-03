.section .text.mfl_dot_block_sse2,"ax"
.global mfl_dot_block_sse2
.hidden mfl_dot_block_sse2
mfl_dot_block_sse2:
    # rdi: 32 signed weights; rsi: 32 FP32 activations.
    # edx/ecx: scale and incoming sum, transferred as integer bit patterns.
    movd xmm1, edx
    movd xmm0, ecx
    xor eax, eax
1:
    movsx ecx, byte ptr [rdi + rax]
    cvtsi2ss xmm2, ecx
    mulss xmm2, xmm1
    mulss xmm2, [rsi + rax * 4]
    addss xmm0, xmm2
    inc eax
    cmp eax, 32
    jne 1b
    movd eax, xmm0
    ret
