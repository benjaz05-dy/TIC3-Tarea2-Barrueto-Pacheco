#pragma once
#include <stdint.h>
#include <stddef.h>
typedef void (*fifo_acc_fn)(void *, const uint8_t *);
typedef struct {
    uint32_t skipped;
    uint32_t saturated_skips;
    uint32_t malformed;
    size_t consumed;
} fifo_result_t;
/* Un frame parcial se repite entero en la siguiente transaccion del BMI270.
 * No concatenar ese sufijo con el siguiente burst. */
fifo_result_t fifo_parse(const uint8_t *data, size_t size, fifo_acc_fn acc, void *arg);
