/***************************************************************************************************
 * calci32_timer.c
 * 
 * Function and definitions used to manage timers in the 'calci32' architecture.
 * 
 * This library is part of the calcic compiler, written by @dabecart. 2026.
***************************************************************************************************/

#include <calci32_timer.h>

// External definition found in <calci32_timer.h>
volatile TimerHandler *htim0 = (volatile TimerHandler*) 0x04000000;
