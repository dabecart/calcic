/***************************************************************************************************
 * <calci32_timer.h>
 * 
 * Function and definitions used to manage timers in the 'calci32' architecture.
 * 
 * This library is part of the calcic compiler, written by @dabecart. 2026.
***************************************************************************************************/

#ifndef _CALCIC_CALCI32_TIMER_h
#define _CALCIC_CALCI32_TIMER_h

#include <stddef.h>
#include <stdint.h>

typedef struct TimerHandler {
    // Current value of the timer.
    uint32_t TIM;
    // Divider value of the timer.
    uint32_t DIV;
} TimerHandler;

#define TIMER_NOW(htim) ((htim)->TIM)

// Main GPIO handler declaration. Use as a parameter for the functions above.
extern volatile TimerHandler *htim0;

#endif // _CALCIC_CALCI32_TIMER_h