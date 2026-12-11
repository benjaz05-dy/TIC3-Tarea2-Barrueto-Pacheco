#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
void wifi_iniciar(void);
bool tcp_conectar(void);
void tcp_desconectar(void);
/* 1 linea, 0 incompleta, -1 desconectado, -2 demasiado larga */
int tcp_comando(char *linea, size_t capacidad, bool bloquear);
bool tcp_frame(uint8_t tipo, uint32_t sesion, const void *datos, uint16_t cantidad);
