    # ----------------------------------------------------------------------------------------------
    # udiv.s
    #
    # This function is part of the <stdlib.h> standard library. Optimized for the calci32 architecture.
    #
    # This library is part of the calcic compiler, written by @dabecart. 2026.
    # ----------------------------------------------------------------------------------------------

    .section text.udiv
    .globl udiv
udiv:
    # udiv_t.quot is returned in %r0, udiv_t.rem in %r1. "div" gives you the quotient and remainder.
    mov     %r0, %op1
    mov     %r1, %op2
    udiv    %r0, %r1
    ret