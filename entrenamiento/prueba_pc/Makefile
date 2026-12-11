# Compila la inferencia del ESP32 en el PC para verificarla contra Python
CC      ?= gcc
CFLAGS  ?= -std=c99 -O2 -Wall -Wextra -Wpedantic -D_POSIX_C_SOURCE=199309L
SRC_ESP  = ../../sensores/esp32_inferencia

prueba_pc: prueba_pc.c $(SRC_ESP)/ml_inferencia.c $(SRC_ESP)/ml_autoprueba.c $(SRC_ESP)/*.h
	$(CC) $(CFLAGS) -I$(SRC_ESP) -o $@ prueba_pc.c $(SRC_ESP)/ml_inferencia.c $(SRC_ESP)/ml_autoprueba.c -lm

clean:
	rm -f prueba_pc
