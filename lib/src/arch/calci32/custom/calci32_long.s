# *************************************************************************************************
# - calci32_long.s
# 
# - Functions used by the calci32 architecture to manipulate long values.
# - This library is part of the calcic compiler, written by @dabecart. 2026.
# **************************************************************************************************

    .section text.__sum_long
    .globl __sum_ulong
    .globl __sum_long
__sum_ulong:
__sum_long:
    mov        %r0, %op1
    mov        %r2, %op2
    add        %r0
    mov        %r1, %op1
    mov        %r3, %op2
    addc       %r1
    ret

    .section text.__subtract_ulong
    .globl __subtract_ulong
    .globl __subtract_long
__subtract_ulong:
__subtract_long:
    mov        %r0, %op1
    mov        %r2, %op2
    sub        %r0
    mov        %r1, %op1
    mov        %r3, %op2
    subc       %r1
    ret

    .section text.__equal_ulong
    .globl __equal_ulong
    .globl __equal_long
__equal_ulong:
__equal_long:
    mov    %r0, %op1
    mov    %r2, %op2
    sub
    seq    %r0
    bne    __equal_long_exit
    mov    %r1, %op1
    mov    %r3, %op2
    sub
    seq    %r0
__equal_long_exit:
    ret

    .section text.__not_equal_ulong
    .globl __not_equal_ulong
    .globl __not_equal_long
__not_equal_ulong:
__not_equal_long:
    mov    %r0, %op1
    mov    %r2, %op2
    sub
    sne    %r0
    bne    __not_equal_long_exit
    mov    %r1, %op1
    mov    %r3, %op2
    sub
    sne    %r0
__not_equal_long_exit:
    ret

    .section text.__less_than_long
    .globl __less_than_long
__less_than_long:
# To compare two signed numbers, the high word is compared using signed operations but the low part is compared
# using unsigned operations. Example: 0xFFFFFFFF_00000000 < 0xFFFFFFFF_80000000. High words are the same, comparing
# the low words, we have to do it without sign to make it work.
    mov    %r1, %op1
    mov    %r3, %op2
    sub
    sls    %r4
    bne    __less_than_long_exit
    mov    %r0, %op1
    mov    %r2, %op2
    sub
    slu    %r4
__less_than_long_exit:
    mov    %r4, %r0
    ret

    .section text.__less_or_equal_long
    .globl __less_or_equal_long
__less_or_equal_long:
    mov    %r1, %op1
    mov    %r3, %op2
    sub
    sles   %r4
    bne    __less_or_equal_long_exit
    mov    %r0, %op1
    mov    %r2, %op2
    sub
    sleu   %r4
__less_or_equal_long_exit:
    mov    %r4, %r0
    ret

    .section text.__greater_than_long
    .globl __greater_than_long
__greater_than_long:
    mov    %r1, %op1
    mov    %r3, %op2
    sub
    sgs    %r4
    bne    __greater_than_long_exit
    mov    %r0, %op1
    mov    %r2, %op2
    sub
    sgu    %r4
__greater_than_long_exit:
    mov    %r4, %r0
    ret

    .section text.__greater_or_equal_long
    .globl __greater_or_equal_long
__greater_or_equal_long:
    mov    %r1, %op1
    mov    %r3, %op2
    sub
    sges   %r4
    bne    __greater_or_equal_long_exit
    mov    %r0, %op1
    mov    %r2, %op2
    sub
    sgeu   %r4
__greater_or_equal_long_exit:
    mov    %r4, %r0
    ret

    .section text.__less_than_ulong
    .globl __less_than_ulong
__less_than_ulong:
    mov    %r1, %op1
    mov    %r3, %op2
    sub
    slu    %r4
    bne    __less_than_ulong_exit
    mov    %r0, %op1
    mov    %r2, %op2
    sub
    slu    %r4
__less_than_ulong_exit:
    mov    %r4, %r0
    ret

    .section text.__less_or_equal_ulong
    .globl __less_or_equal_ulong
__less_or_equal_ulong:
    mov    %r1, %op1
    mov    %r3, %op2
    sub
    sleu   %r4
    bne    __less_or_equal_ulong_exit
    mov    %r0, %op1
    mov    %r2, %op2
    sub
    sleu   %r4
__less_or_equal_ulong_exit:
    mov    %r4, %r0
    ret

    .section text.__greater_than_ulong
    .globl __greater_than_ulong
__greater_than_ulong:
    mov    %r1, %op1
    mov    %r3, %op2
    sub
    sgu    %r4
    bne    __greater_than_ulong_exit
    mov    %r0, %op1
    mov    %r2, %op2
    sub
    sgu    %r4
__greater_than_ulong_exit:
    mov    %r4, %r0
    ret

    .section text.__greater_or_equal_ulong
    .globl __greater_or_equal_ulong
__greater_or_equal_ulong:
    mov    %r1, %op1
    mov    %r3, %op2
    sub
    sgeu   %r4
    bne    __greater_or_equal_ulong_exit
    mov    %r0, %op1
    mov    %r2, %op2
    sub
    sgeu   %r4
__greater_or_equal_ulong_exit:
    mov    %r4, %r0
    ret

    .section text.__not_ulong
    .globl __not_ulong
    .globl __not_long
__not_ulong:
__not_long:
# !x is the same as x == 0.
    mov    %r0, %op1
    seq    %r0
    bne    __not_long_exit
    mov    %r1, %op1
    seq    %r0
__not_long_exit:
    ret

    .section text.__bitwise_complement_ulong
    .globl __bitwise_complement_ulong
    .globl __bitwise_complement_long
__bitwise_complement_ulong:
__bitwise_complement_long:
    mov        %r0, %op1
    not        %r0
    mov        %r1, %op1
    not        %r1
    ret

    .section text.__negation_ulong
    .globl __negation_ulong
    .globl __negation_long
__negation_ulong:
__negation_long:
# To negate a number in 2s compliment, invert all bits and add one to the number.
    fun        __bitwise_complement_long
    fun        __increment_long
    ret

    .section text.__increment_ulong
    .globl __increment_ulong
    .globl __increment_long
__increment_ulong:
__increment_long:
    inc        %r0
    mov        %r1, %op1
    clr        %op2
    addc       %r1
    ret

    .section text.__decrement_ulong
    .globl __decrement_ulong
    .globl __decrement_long
__decrement_ulong:
__decrement_long:
    dec        %r0
    mov        %r1, %op1
    clr        %op2
    subc       %r1
    ret

    .section text.__logic_left_shift_ulong
    .globl __logic_left_shift_ulong
    .globl __logic_left_shift_long
__logic_left_shift_ulong:
__logic_left_shift_long:
# For 0 <= b < 32:     ret_h = (a_h << b) | (a_l >> (32-b)),   ret_l = a_l << b
# For 32 <= b < 64:    ret_h = a_l << (b - 32),                ret_l = 0
    mov        $32, %op1
    mov        %r2, %op2
    sub        %r4              # 32 - b -> r4
    bles       __logic_left_over_32
    mov        %r1, %op1
    shl        %r5              # (a_h << b) -> r5
    mov        %r0, %op1
    shl        %r6              # (a_l << b) -> r6
    mov        %r4, %op2
    shr        %op2             # (a_l >> (32-b)) -> op2
    mov        %r5, %op1
    or         %r1
    mov        %r6, %r0
    ret
__logic_left_over_32:
    mov        %r4, %op1
    neg        %op2             # b - 32 -> op2
    mov        %r0, %op1
    shl        %r1              # a_l << (b - 32) -> r1
    clr        %r0
    ret

    .section text.__logic_right_shift_ulong
    .globl __logic_right_shift_ulong
__logic_right_shift_ulong:
# For 0 <= b < 32:     ret_h = a_h >> b,   ret_l = (a_l >> b) | (a_h << (32-b))
# For 32 <= b < 64:    ret_h = 0,          ret_l = a_h >> (b - 32)
    mov        $32, %op1
    mov        %r2, %op2
    sub        %r4              # 32 - b -> r4
    bles       __logic_right_over_32
    mov        %r0, %op1
    shr        %r5              # (a_l >> b) -> r5
    mov        %r1, %op1
    shr        %r6              # (a_h >> b) -> r6
    mov        %r4, %op2
    shl        %op2             # (a_h << (32-b)) -> op2
    mov        %r5, %op1
    or         %r0
    mov        %r6, %r1
    ret
__logic_right_over_32:
    mov        %r4, %op1
    neg        %op2             # b - 32 -> op2
    mov        %r1, %op1
    shr        %r0              # a_h >> (b - 32) -> r0
    clr        %r1
    ret

    .section text.__arithmetic_right_shift_long
    .globl __arithmetic_right_shift_long
__arithmetic_right_shift_long:
# For 0 <= b < 32:     ret_h = a_h shra b,   ret_l = (a_l >> b) | (a_h << (32-b))
# For 32 <= b < 64:    ret_h = a_h shra 31,  ret_l = a_h shra (b - 32)
    mov        $32, %op1
    mov        %r2, %op2
    sub        %r4  # 32 - b -> r4
    bles       __arithmetic_right_over_32
    mov        %r0, %op1
    shr        %r5  # (a_l >> b) -> r5
    mov        %r1, %op1
    shra       %r6  # (a_h shra b) -> r6
    mov        %r4, %op2
    shl        %op2  # (a_h << (32-b)) -> op2
    mov        %r5, %op1
    or         %r0
    mov        %r6, %r1
    ret
__arithmetic_right_over_32:
    mov        %r4, %op1
    neg        %op2  # b - 32 -> op2
    mov        %r1, %op1
    shra       %r0  # a_h shra (b - 32) -> r1
    mov        $31, %op2
    shra       %r1  # a_h shra 31 -> r1
    ret

    .section text.__bitwise_and_ulong
    .globl __bitwise_and_ulong
    .globl __bitwise_and_long
__bitwise_and_ulong:
__bitwise_and_long:
    mov        %r0, %op1
    mov        %r2, %op2
    and        %r0
    mov        %r1, %op1
    mov        %r3, %op2
    and        %r1
    ret

    .section text.__bitwise_or_ulong
    .globl __bitwise_or_ulong
    .globl __bitwise_or_long
__bitwise_or_ulong:
__bitwise_or_long:
    mov        %r0, %op1
    mov        %r2, %op2
    or         %r0
    mov        %r1, %op1
    mov        %r3, %op2
    or         %r1
    ret

    .section text.__bitwise_xor_ulong
    .globl __bitwise_xor_ulong
    .globl __bitwise_xor_long
__bitwise_xor_ulong:
__bitwise_xor_long:
    mov        %r0, %op1
    mov        %r2, %op2
    xor        %r0
    mov        %r1, %op1
    mov        %r3, %op2
    xor        %r1
    ret

    .section text.__multiplication_ulong
    .globl __multiplication_ulong
__multiplication_ulong:
#
# With r0 = b, r1 = a, r2 = d, r3 = c:
# (a*2^32 + b) * (c*2^32 + d) = (ab)*2^64 + (bc + ad)*2^32 + bd
# ^OP0        ^OP1            ^OP2
# If we split this sum in 32-bit operations:
# OP2H    OP2L
# OP1H    OP1L
# + OP0H    OP0L
# \-------------------------------
# (out of bounds)|RESH    RESL
#
    mov        %r0, %op1
    mov        %r3, %op2
    umul       %r4  # bc -> r4
    mov        %r1, %op1
    mov        %r2, %op2
    umul       %op2  # ad -> op2
    mov        %r4, %op1  # bc -> op1
    add        %r4  # bc + ad = OP1L -> r4
    mov        %r0, %op1
    mov        %r2, %op2
    umul       %r0, %op1  # bd = OP2H & OP2L -> op1 & r0
    mov        %r4, %op2
    add        %r1  # OP2H + OP1L -> r1
    ret

    .section text.__multiplication_long
    .globl __multiplication_long
__multiplication_long:
    psh %r10

    # a < 0 -> r4
    mov %r1, %op1
    sfns %r4
    bfnr __multiplication_long_check_second
    # If a < 0, a = -a
    not %r1
    mov %r0, %op1
    not %r0
    inc %r0
    mov %r1, %op1
    clr %op2
    addc %r1

__multiplication_long_check_second:
    # b < 0 -> r5
    mov %r3, %op1
    sfns %r5
    bfnr __multiplication_long_sign_flip
    # If b < 0, b = -b
    not %r3
    mov %r2, %op1
    not %r2
    inc %r2
    mov %r3, %op1
    clr %op2
    addc %r3

__multiplication_long_sign_flip:
    # r4 xor r5 -> r10
    mov %r4, %op1
    mov %r5, %op2
    xor %r10

    fun __multiplication_ulong

    # Change the result's sign if only a or b were negative.
    mov %r10, %op1
    bfzs __multiplication_long_exit
    fun __negation_long

__multiplication_long_exit:
    pop %r10
    ret

    .section text.__division_algorithm
    .globl __division_algorithm
__division_algorithm:
#
# - With A = a*2^32 + b and B = c*2^32 + d, we will calculate A/B and A mod B at once.
# -          ^r1      ^r0       ^r3      ^r2
#
    mov        %r3, %r5
    seq        %op1
    mov        %r2, %r4
    seq        %r9  # Save it for the 32-bit high check.
    mov        %r9, %op2
    and
    bne        __division_algorithm_dividing_by_zero
# Is r1 = r3 = 0?
    mov        %r1, %r1
    seq        %op2
    and
    bne        __division_algorithm_32_bit_low
# Is r0 = r2 = 0?
    mov        %r9, %op1
    mov        %r0, %r0
    seq        %op2
    and
    bne        __division_algorithm_32_bit_high
    mov        $64, %r9
    clr        %r2
    clr        %r3
# Quotient:                [0] = r0, [1] = r1 <- This contains the dividend at the beginning.
# Remainder:               [0] = r2, [1] = r3
# Divisor:                 [0] = r4, [1] = r5
# Temporary subtraction:   [0] = r6, [1] = r7
__division_algorithm_loop_start:
    set        %op2
    mov        %r0, %op1
    shl        %r0
    mov        %r1, %op1
    rol        %r1
    mov        %r2, %op1  # Transfer the dividend to the remainder a bit at a time.
    rol        %r2
    mov        %r3, %op1
    rol        %r3
    mov        %r2, %op1  # Try to subtract: remainder - divisor
    mov        %r4, %op2
    sub        %r6
    mov        %r3, %op1
    mov        %r5, %op2
    subc       %r7
    bfcs       __division_algorithm_next_bit
    fun        __increment_long  # The subtraction was possible. Increment the quotient.
    mov        %r6, %r2  # Move the subtracted values to the remainder.
    mov        %r7, %r3
__division_algorithm_next_bit:
    dec        %r9
    bne        __division_algorithm_loop_start
    ret
__division_algorithm_dividing_by_zero:
# Divisor is zero. Return -1 on both quotient and remainder.
    clr        %r0
    dec        %r0
    mov        %r0, %r1
    mov        %r0, %r2
    mov        %r0, %r3
    ret
__division_algorithm_32_bit_low:
    mov        %r0, %op1
    mov        %r2, %op2
    udiv       %r0, %r2
    clr        %r1
    clr        %r3
    ret
__division_algorithm_32_bit_high:
    mov        %r1, %op1
    mov        %r3, %op2
    udiv       %r0, %r3
    clr        %r1
    clr        %r2
    ret

    .section text.__division_ulong
    .globl __division_ulong
__division_ulong:
    fun    __division_algorithm
    ret

    .section text.__modulus_ulong
    .globl __modulus_ulong
__modulus_ulong:
    fun    __division_algorithm
    mov    %r2, %r0
    mov    %r3, %r1
    ret

    .section text.__division_long
    .globl __division_long
__division_long:
    psh %r10

    # a < 0 -> r4
    mov %r1, %op1
    sfns %r4
    bfnr __division_long_check_second
    # If a < 0, a = -a
    not %r1
    mov %r0, %op1
    not %r0
    inc %r0
    mov %r1, %op1
    clr %op2
    addc %r1

__division_long_check_second:
    # b < 0 -> r5
    mov %r3, %op1
    sfns %r5
    bfnr __division_long_sign_flip
    # If b < 0, b = -b
    not %r3
    mov %r2, %op1
    not %r2
    inc %r2
    mov %r3, %op1
    clr %op2
    addc %r3

__division_long_sign_flip:
    # r4 xor r5 -> r10
    mov %r4, %op1
    mov %r5, %op2
    xor %r10

    fun __division_ulong

    # Change the result's sign if only a or b were negative.
    mov %r10, %op1
    bfzs __division_long_exit
    fun __negation_long

__division_long_exit:
    pop %r10
    ret

    .section text.__modulus_long
    .globl __modulus_long
__modulus_long:
    psh %r10

    # a < 0 -> r4
    mov %r1, %op1
    sfns %r4
    bfnr __modulus_long_check_second
    # If a < 0, a = -a
    not %r1
    mov %r0, %op1
    not %r0
    inc %r0
    mov %r1, %op1
    clr %op2
    addc %r1

__modulus_long_check_second:
    # b < 0 -> r5
    mov %r3, %op1
    sfns %r5
    bfnr __modulus_long_sign_flip
    # If b < 0, b = -b
    not %r3
    mov %r2, %op1
    not %r2
    inc %r2
    mov %r3, %op1
    clr %op2
    addc %r3

__modulus_long_sign_flip:
    # r4 xor r5 -> r10
    mov %r4, %op1
    mov %r5, %op2
    xor %r10

    fun __modulus_ulong

    # Change the result's sign if only a or b were negative.
    mov %r10, %op1
    bfzs __modulus_long_exit
    fun __negation_long

__modulus_long_exit:
    pop %r10
    ret

    .section text.__signExtend_long
    .globl __signExtend_long
__signExtend_long:
    # If the lower part is negative, set to -1 the upper part to sign extend.
    clr     %r1
    mov     %r0, %op1
    bfnr    __signExtend_long_exit
    dec     %r1
__signExtend_long_exit:
    ret