#ifdef ARCH_SUPPORTS_FLOAT
/***************************************************************************************************
 * lround.c
 * 
 * This function is part of the <math.h> standard library.
 * 
 * This library is part of the calcic compiler, written by @dabecart. 2026.
***************************************************************************************************/

#include <math.h>

long lround(double x) {
    return (long) round(x);
}

#endif // ARCH_SUPPORTS_FLOAT
