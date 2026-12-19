/***************************************************************************************************
 * calci32_gpio.c
 * 
 * Function and definitions used to manage GPIOs in the 'calci32' architecture.
 * 
 * This library is part of the calcic compiler, written by @dabecart. 2026.
***************************************************************************************************/

#include <calci32_gpio.h>

// External definition found in <calci32_gpio.h>
volatile GPIO_Handler *hgpio0 = (volatile GPIO_Handler*) 0x03000000;

GPIODirection gpio_getDirection(volatile GPIO_Handler *hgpio, uint32_t pin) {
    if (hgpio == NULL || pin >= GPIO_PIN_COUNT) { 
        return GPIO_DIR_INVALID;
    }

    uint32_t masked = hgpio->DIR & (1 << pin);
    if (!masked) {
        // If the bit is 0, then it's an input.
        return GPIO_DIR_INPUT; 
    }
    return GPIO_DIR_OUTPUT;
}

int gpio_setDirection(volatile GPIO_Handler *hgpio, uint32_t pin, GPIODirection direction) {
    if (hgpio == NULL || pin >= GPIO_PIN_COUNT) { 
        return 0;
    }

    uint32_t mask = 1 << pin;
    hgpio->DIR = (hgpio->DIR & (~mask)) | ((direction << pin) & mask);
    return 1;
}

int gpio_writeValue(volatile GPIO_Handler *hgpio, uint32_t pin, GPIOValue value) {
    if (hgpio == NULL || pin >= GPIO_PIN_COUNT) { 
        return 0;
    }

    uint32_t mask = 1 << pin;
    hgpio->WR = (hgpio->WR & (~mask)) | ((value << pin) & mask);
    return 1;
}

GPIOValue gpio_getValue(volatile GPIO_Handler *hgpio, uint32_t pin) {
    if (hgpio == NULL || pin >= GPIO_PIN_COUNT) { 
        return 0;
    }

    uint32_t masked = hgpio->VAL & (1 << pin);
    if (!masked) {
        // If the bit is 0, then it's low.
        return GPIO_LOW; 
    }
    return GPIO_HIGH;
}
