/***************************************************************************************************
 * <calci32_uart.h>
 * 
 * Function and definitions used on UART communications in the 'calci32' architecture.
 * 
 * This library is part of the calcic compiler, written by @dabecart. 2026.
***************************************************************************************************/

#ifndef _CALCIC_CALCI32_UART_h
#define _CALCIC_CALCI32_UART_h

#include <stddef.h>
#include <stdint.h>

typedef enum UART_Baudrate {
    UART_B9600    = 0b000,
    UART_B19200   = 0b001,
    UART_B38400   = 0b010,
    UART_B115200  = 0b011,
    UART_B230400  = 0b100,
    UART_B460800  = 0b101,
    UART_B921600  = 0b110,
    UART_B1000000 = 0b111,

    UART_BUNKNOWN = -1
} UART_Baudrate;

typedef struct UART_RegCTRL {
    // Selects the baudrate of the UART. 9600 on power on.
    UART_Baudrate   baudrate    : 3;
    // Enables echo. Useful for console applications without rising IRQs. When echo is enabled,
    // nothing sent from the computer actually reaches the TX pin though the UART may seem to work 
    // as usual.
    uint32_t        echoEnabled : 1;
    uint32_t                    : 12;
    // Set to 1 to enable the UART.
    uint32_t        enable      : 1;
    uint32_t                    : 0;
} UART_RegCTRL;

typedef struct UART_RegSTATUS {
    uint32_t        busy        : 1;
    uint32_t        rxReady     : 1;
    uint32_t                    : 0;
} UART_RegSTATUS;

typedef struct UART_Handler {
    UART_RegCTRL    CTRL;
    UART_RegSTATUS  STATUS;
    uint32_t        DIN;
    uint32_t        DOUT;
} UART_Handler;

UART_Baudrate uart_getBaudrate(volatile UART_Handler *huart);
int uart_setBaudrate(volatile UART_Handler *huart, UART_Baudrate baudrate);

int uart_isEchoEnabled(volatile UART_Handler *huart);
int uart_enableEcho(volatile UART_Handler *huart);
int uart_disableEcho(volatile UART_Handler *huart);

int uart_isEnabled(volatile UART_Handler *huart);
int uart_enable(volatile UART_Handler *huart);
int uart_disable(volatile UART_Handler *huart);
int uart_enableIRQ(volatile UART_Handler *huart);
int uart_disableIRQ(volatile UART_Handler *huart);

int uart_receive(volatile UART_Handler *huart, uint8_t *buf, const size_t len);
int uart_receiveUntil(volatile UART_Handler *huart, uint8_t *buf, const size_t maxLen, const uint8_t delimiter);
int uart_transmit(volatile UART_Handler *huart, const uint8_t *buf, const size_t len);

int uart_receiveIRQ(volatile UART_Handler *huart, uint8_t *buf, const size_t len);
int uart_transmitIRQ(volatile UART_Handler *huart, const uint8_t *buf, const size_t len);

// Main UART handler declaration. Use as a parameter for the functions above.
extern volatile UART_Handler *huart0;

extern void (*UART_IRQ_RxFinishedCallback)(volatile UART_Handler *huart);
extern void (*UART_IRQ_TxFinishedCallback)(volatile UART_Handler *huart);

#endif // _CALCIC_CALCI32_UART_h