/***************************************************************************************************
 * <calci32_gpio.h>
 * 
 * Function and definitions used to manage GPIOs in the 'calci32' architecture.
 * 
 * This library is part of the calcic compiler, written by @dabecart. 2026.
***************************************************************************************************/

#ifndef _CALCIC_CALCI32_GPIO_h
#define _CALCIC_CALCI32_GPIO_h

#include <stddef.h>
#include <stdint.h>

#define GPIO_PIN_COUNT 23

typedef enum GPIODirection {
    GPIO_DIR_INPUT      = 0,
    GPIO_DIR_OUTPUT     = 1,
    GPIO_DIR_INVALID
} GPIODirection;

typedef enum GPIOValue {
    GPIO_LOW  = 0,
    GPIO_HIGH = 1,
    GPIO_INVALID
} GPIOValue;

typedef struct GPIO_Handler {
    // Sets the direction of the GPIOs.
    uint32_t        DIR;
    // Reads the GPIO values (in both input and output modes).
    uint32_t        VAL;
    // Writes the GPIO values configured as outputs. Doesn't do anything on input pins.
    uint32_t        WR;
} GPIO_Handler;

GPIODirection gpio_getDirection(volatile GPIO_Handler *hgpio, uint32_t pin);
int gpio_setDirection(volatile GPIO_Handler *hgpio, uint32_t pin, GPIODirection direction);

int gpio_writeValue(volatile GPIO_Handler *hgpio, uint32_t pin, GPIOValue value);
GPIOValue gpio_getValue(volatile GPIO_Handler *hgpio, uint32_t pin);

// Main GPIO handler declaration. Use as a parameter for the functions above.
extern volatile GPIO_Handler *hgpio0;

#endif // _CALCIC_CALCI32_GPIO_h