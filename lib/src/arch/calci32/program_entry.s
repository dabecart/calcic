    # ----------------------------------------------------------------------------------------------
    # Boot up vectors.
    # ----------------------------------------------------------------------------------------------
    # Set the IRQ vector.
    .section irq_v
    .long _irqh

    # Set the reset vector.
    .section reset_v
    .long _start

    # ----------------------------------------------------------------------------------------------
    # IRQ Handler.
    # ----------------------------------------------------------------------------------------------
    .section text._program_entry_irqh
    .globl _irqh
_irqh:
    # Push the general registers.
    psh %r0
    psh %r1
    psh %r2
    psh %r3
    psh %r4
    psh %r5
    psh %r6
    psh %r7
    psh %r8
    psh %r9
    psh %r10
    psh %r11

    # Fetch the IRQ destination address and run the function.
    mov 0x7f000000, %r0
    fun %r0

    # Restore the general registers.
    pop %r11
    pop %r10
    pop %r9
    pop %r8
    pop %r7
    pop %r6
    pop %r5
    pop %r4
    pop %r3
    pop %r2
    pop %r1
    pop %r0

    # Exit IRQ handler.
    reti

    # ----------------------------------------------------------------------------------------------
    # Program entry.
    # ----------------------------------------------------------------------------------------------
    .section text._program_entry_start
    .globl	_start
_start:
    # Initialize the stack. Round down the stack start to make it 16-bit aligned.
    mov     $__stack_start, %op1
    mov     $0xFFFFFFF0, %op2
    and     %rsp
    mov     %rsp, %rsb

    # Initialize the data section: copy from the data_dump section to the data section.
    #   - %r0  : Temporary register.
    #   - %r1  : Number of 32-bit words to clear.
    #   - %r2  : Source pointer in data_dump. It is incremented in steps of 4.
    #   - %r3  : Destination pointer in data. It is incremented in steps of 4.
    mov     $__DATA_SIZE, %op1
    mov     $2, %op2
    shr     %r1
    beq     _data_copy_loop_end     # If there's nothing to clear, skip it.
    
    mov     $__data_dump_start, %r2
    mov     $__data_start, %r3
    mov     $4, %op2
    clr     %r0
_data_copy_loop:
    mov     (%r2), %r0
    sto     %r0, (%r3)
    mov     %r2, %op1
    add     %r2
    mov     %r3, %op1
    add     %r3
    dec     %r1
    bne     _data_copy_loop
_data_copy_loop_end:

    # Initialize the bss section: write zeros.
    #   - %r0  : Zero.
    #   - %r1  : Number of 32-bit words to clear.
    #   - %r2  : Pointer to clear. It is incremented in steps of 4.
    mov     $__BSS_SIZE, %op1
    mov     $2, %op2
    shr     %r1
    beq     _bss_clear_loop_end     # If there's nothing to clear, skip it.
    
    mov     $__bss_start, %r2
    mov     $4, %op2
    clr     %r0
_bss_clear_loop:
    sto     %r0, (%r2)
    mov     %r2, %op1
    add     %r2
    dec     %r1
    bne     _bss_clear_loop
_bss_clear_loop_end:

    # Call the main function.
    fun     main

    # Infinite loop.
_end:
    brk
    jmp     _end
