/* =====================================================================
 * ml_inferencia.h  -  Inferencia de modelos de ML en C puro (C99)
 * =====================================================================
 * Funciona en ESP32-S3 (Arduino o ESP-IDF) y en un PC (para pruebas).
 * No usa memoria dinámica (malloc): todos los buffers son estáticos.
 * Las funciones NO son reentrantes: llamarlas desde UNA sola tarea.
 *
 * FORMATO DE LA VENTANA
 *   const float *ventana  ->  ML_TAM_VENTANA * 3 valores en [g], en orden
 *   ventana[t*3 + 0] = ax(t),  ventana[t*3 + 1] = ay(t),  ventana[t*3 + 2] = az(t)
 *   t = 0 es la muestra MÁS ANTIGUA.
 *
 * FLUJO
 *   Clásicos : ml_caracteristicas -> ml_escalar -> ml_naive_bayes / ml_random_forest / ml_svm  [Tarea 2: solo los 6 modelos del enunciado]
 *   CNN      : ml_gaf -> ml_cnn
 *   LSTM     : ml_lstm
 *   Stacking : ml_stacking(emb_cnn, emb_lstm)   (embeddings de ml_cnn y ml_lstm)
 *   Regresión: ml_regresion
 * ===================================================================== */
#ifndef ML_INFERENCIA_H
#define ML_INFERENCIA_H

#include <stdint.h>
/* modelos_esp32_cfg.h y modelos_esp32.h NO vienen hechos: los genera el
 * entrenamiento (entrenamiento/esp32/entrenar.sh). */
#if defined(__has_include)
#if !__has_include("modelos_esp32_cfg.h")
#error "Faltan los modelos. Ejecuta primero entrenamiento/esp32/entrenar.sh"
#endif
#endif
#include "modelos_esp32_cfg.h"     /* tamaños generados por 05_entrenar_esp32.py */

#ifdef __cplusplus
extern "C" {
#endif

#define ML_TAM_IMAGEN (ML_TAM_IMG * ML_TAM_IMG * 3)

/* Nombre de la clase c (0 .. ML_N_CLASES-1) */
const char *ml_nombre_clase(int c);

/* ---------- Clasificadores clásicos ---------- */
/* 35 características (mismas y en el mismo orden que el script 01) */
void ml_caracteristicas(const float *ventana, float feat[ML_N_FEAT]);
/* StandardScaler: fe = (feat - media) / escala */
void ml_escalar(const float feat[ML_N_FEAT], float fe[ML_N_FEAT]);

/* Todas devuelven el índice de la clase. 'prob' puede ser NULL. */
int ml_naive_bayes(const float fe[ML_N_FEAT], float *prob);
int ml_random_forest(const float fe[ML_N_FEAT], float *prob);
int ml_svm(const float fe[ML_N_FEAT]);

/* ---------- Redes neuronales ---------- */
/* Ventana -> imagen GAF (ML_TAM_IMG x ML_TAM_IMG x 3, canales al final) */
void ml_gaf(const float *ventana, float img[ML_TAM_IMAGEN]);

/* 'prob' y 'emb' pueden ser NULL. emb = salida de la capa "embedding" */
int ml_cnn(const float img[ML_TAM_IMAGEN], float *prob, float emb[CNN_EMB]);
int ml_lstm(const float *ventana, float *prob, float emb[LSTM_EMB]);
int ml_stacking(const float emb_cnn[CNN_EMB], const float emb_lstm[LSTM_EMB], float *prob);

/* ---------- Regresión ---------- */
/* Pronostica las próximas REG_HORIZONTE muestras: salida[k*3 + eje] en [g] */
void ml_regresion(const float *ventana, float salida[REG_HORIZONTE * 3]);

#ifdef __cplusplus
}
#endif

#endif /* ML_INFERENCIA_H */
