    # ----------------------------------------------------------------------------------------------
    # uldiv.s
    #
    # This function is part of the <stdlib.h> standard library. Optimized for the calci32 architecture.
    #
    # This library is part of the calcic compiler, written by @dabecart. 2026.
    # ----------------------------------------------------------------------------------------------

    .section text.uldiv
    .globl uldiv
uldiv:
    # Call __division_algorithm, defined inside calci32_long.s.
    fun __division_algorithm
    ret