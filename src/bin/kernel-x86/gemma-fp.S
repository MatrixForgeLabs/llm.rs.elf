/*
 * x86_64-unknown-none uses the soft-float ABI. These four helpers keep
 * operands and the result in integer registers at the ABI boundary, while
 * executing the arithmetic with SSE2. Boot initializes MXCSR before Rust.
 * Only the opt-in Gemma kernel includes these definitions.
 */
.section .text.gemma_fp,"ax",@progbits
.macro scalar name, op
    .global \name
    .type \name, @function
\name:
    movd xmm0, edi
    movd xmm1, esi
    \op xmm0, xmm1
    movd eax, xmm0
    ret
    .size \name, .-\name
.endm
scalar __addsf3, addss
scalar __subsf3, subss
scalar __mulsf3, mulss
scalar __divsf3, divss
