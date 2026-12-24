#ifdef ARCH_SUPPORTS_FLOAT
/***************************************************************************************************
 * lroundf.c
 * 
 * This function is part of the <math.h> standard library.
 * 
 * This library is part of the calcic compiler, written by @dabecart. 2026.
***************************************************************************************************/

#include <math.h>

long lroundf(float x) {
    return (long) roundf(x);
}

#endif // ARCH_SUPPORTS_FLOAT
