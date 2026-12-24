/***************************************************************************************************
 * arch.c
 * 
 * Functions which are dependent on the system architecture. Only used during compilation of the 
 * libraries.
 * 
 * This library is part of the calcic compiler, written by @dabecart. 2026.
***************************************************************************************************/

#include <arch.h>

// These functions aren't defined as of yet by the calci32 architecture, so they're left as error
// returning functions.

void *__arch_allocate_memory(size_t size) {
    return NULL;
}

int __arch_deallocate_memory(void* ptr, size_t size) {
    return -1;
}

int __arch_open_file(const char* path, int flags) {
    return -1;
}

int __arch_close_file(int fd) {
    return -1;
}

intmax_t __arch_write_file(int fd, const void *buf, size_t count) {
    return -1;
}

intmax_t __arch_read_file(int fd, void *buf, size_t count) {
    return -1;
}
