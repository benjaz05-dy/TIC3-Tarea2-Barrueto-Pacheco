/* ml_autoprueba.h - Compara la inferencia en C con las respuestas de Python
 * (vectores_prueba.h). Se usa en el PC (prueba_pc/) y en el ESP32 al arrancar. */
#ifndef ML_AUTOPRUEBA_H
#define ML_AUTOPRUEBA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* imprimir: función que muestra un texto (printf en PC, Serial.print en ESP32)
 * micros:   reloj en microsegundos (para medir el tiempo de cada modelo)
 * Devuelve el número de discrepancias (0 = todo coincide con Python). */
int ml_autoprueba(void (*imprimir)(const char *texto), uint32_t (*micros)(void));

#ifdef __cplusplus
}
#endif

#endif
