/* prueba_pc.c - Compila el MISMO código C del ESP32 en el PC y lo compara con Python.
 * Uso:  make && ./prueba_pc  */
#include <stdio.h>
#include <stdint.h>
#include <time.h>
#include "ml_autoprueba.h"

static void imprimir(const char *s) { fputs(s, stdout); }

static uint32_t micros(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint32_t)(t.tv_sec * 1000000u + t.tv_nsec / 1000u);
}

int main(void)
{
    return ml_autoprueba(imprimir, micros) == 0 ? 0 : 1;
}
