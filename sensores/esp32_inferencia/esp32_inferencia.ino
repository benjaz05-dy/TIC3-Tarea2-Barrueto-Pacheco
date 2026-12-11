/* =====================================================================
 * esp32_inferencia.ino  -  Clasificación y regresión de actividad en ESP32-S3
 * =====================================================================
 * Lee un acelerómetro triaxial a 50 Hz y cada 1 s clasifica la última
 * ventana de 2 s con 8 modelos (5 clásicos + CNN + LSTM + Stacking) y
 * pronostica las próximas 10 muestras con una LSTM de regresión.
 *
 * ARQUITECTURA (aprovecha los 2 núcleos del ESP32-S3):
 *   Núcleo 0: tareaMuestreo  -> lee el sensor exactamente cada 20 ms
 *                               y guarda en un buffer circular.
 *   Núcleo 1: loop()         -> cuando hay ventana nueva, la copia y
 *                               ejecuta todos los modelos.
 *   Así la inferencia NUNCA retrasa la lectura del sensor.
 *
 * CONEXIÓN MPU-6050 (ESP32-S3-DevKitC):
 *   VCC -> 3V3   GND -> GND   SDA -> GPIO 8   SCL -> GPIO 9
 *   ¡Monta el sensor con la MISMA orientación que al grabar los datos!
 *   (en los datos de entrenamiento, quieto => ay ≈ -1 g)
 *
 * ARDUINO IDE: placa "ESP32S3 Dev Module" (paquete esp32 de Espressif).
 *   Todos los archivos .c/.h de esta carpeta se compilan automáticamente.
 *   Monitor serie a 115200 baudios. Si usas el USB nativo del S3, activa
 *   "USB CDC On Boot: Enabled".
 *
 * ANTES DE COMPILAR: generar los modelos con 2_esp32/entrenamiento/entrenar.sh
 * (crea modelos_esp32.h, modelos_esp32_cfg.h y vectores_prueba.h en esta carpeta).
 * ===================================================================== */
#include <Arduino.h>
#include <Wire.h>
#include <math.h>

#include "ml_inferencia.h"
#include "ml_autoprueba.h"

/* ------------------------------ CONFIGURACIÓN ------------------------------ */
#define FUENTE_MPU6050   1      /* sensor real por I2C                          */
#define FUENTE_SIMULADA  2      /* señales sintéticas (para probar sin sensor)  */
#define FUENTE           FUENTE_SIMULADA

#define PIN_SDA          8
#define PIN_SCL          9
#define MPU_DIRECCION    0x68

#define PASO             50     /* muestras nuevas entre predicciones (1 s)     */
#define AUTOPRUEBA_AL_INICIAR 1 /* compara C vs Python al arrancar              */
#define USAR_CLASICOS    1
#define USAR_REDES       1
#define USAR_REGRESION   1
/* --------------------------------------------------------------------------- */

#define TAM ML_TAM_VENTANA
#define PERIODO_MS (1000 / ML_FS)

/* Buffer circular compartido entre las dos tareas */
static float anillo[TAM][3];
static int8_t anillo_lbl[TAM];            /* etiqueta real (solo en modo simulado) */
static volatile uint32_t n_muestras = 0;
static portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;
static TaskHandle_t tarea_inferencia = NULL;

/* Buffers de trabajo (globales: el stack de loop() es de solo 8 KB) */
static float ventana[TAM * 3];
static int8_t ventana_lbl[TAM];
static float feat[ML_N_FEAT], fe[ML_N_FEAT];
static float imagen[ML_TAM_IMAGEN];
static float pronostico[REG_HORIZONTE * 3];
static bool hay_pronostico = false;
static double suma_mae = 0, suma_mae_base = 0;
static uint32_t n_pronosticos = 0;

/* ============================== SENSOR ============================== */
#if FUENTE == FUENTE_MPU6050
static bool mpu_iniciar(void)
{
    Wire.begin(PIN_SDA, PIN_SCL);
    Wire.setClock(400000);
    Wire.beginTransmission(MPU_DIRECCION);
    Wire.write(0x6B); Wire.write(0x00);           /* PWR_MGMT_1: despertar */
    if (Wire.endTransmission() != 0) return false;
    Wire.beginTransmission(MPU_DIRECCION);
    Wire.write(0x1C); Wire.write(0x00);           /* ACCEL_CONFIG: ±2 g */
    Wire.endTransmission();
    Wire.beginTransmission(MPU_DIRECCION);
    Wire.write(0x1A); Wire.write(0x03);           /* filtro pasa-bajos ~44 Hz */
    Wire.endTransmission();
    return true;
}

static void mpu_leer(float a[3])
{
    Wire.beginTransmission(MPU_DIRECCION);
    Wire.write(0x3B);                             /* ACCEL_XOUT_H */
    Wire.endTransmission(false);
    Wire.requestFrom(MPU_DIRECCION, 6);
    for (int e = 0; e < 3; e++) {
        const uint8_t alto = Wire.read();         /* dos lecturas separadas: en C++ el */
        const uint8_t bajo = Wire.read();         /* orden dentro de una expresión no está definido */
        const int16_t crudo = (int16_t)((alto << 8) | bajo);
        a[e] = crudo / 16384.0f;                  /* ±2 g -> 16384 cuentas por g */
    }
}

#else
/* Señal sintética: mismo modelo que los datos de ejemplo de los scripts */
static int8_t simulada_leer(float a[3])
{
    static const char *const nombres[4] = {"quieto", "caminar", "correr", "saltar"};
    static const float frec[4] = {0.0f, 2.0f, 3.0f, 1.2f};
    static const float amp[4] = {0.02f, 0.4f, 1.2f, 2.0f};
    static int act = 0, restantes = 0, n = 0, clase = 0;
    static float fase[3];
    if (restantes <= 0) {
        act = esp_random() % 4;
        restantes = ML_FS * (6 + esp_random() % 7);    /* 6 a 12 s */
        n = 0;
        for (int e = 0; e < 3; e++) fase[e] = (esp_random() % 6283) / 1000.0f;
        clase = -1;
        for (int c = 0; c < ML_N_CLASES; c++)
            if (strcmp(ml_nombre_clase(c), nombres[act]) == 0) clase = c;
    }
    const float t = (float)n / ML_FS, w = 2.0f * (float)M_PI * frec[act];
    float ruido[3];
    for (int e = 0; e < 3; e++) {                       /* ruido gaussiano (Box-Muller) */
        float u1 = (esp_random() + 1.0f) / 4294967296.0f, u2 = esp_random() / 4294967296.0f;
        ruido[e] = 0.05f * sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)M_PI * u2);
    }
    a[0] = amp[act] * sinf(w * t + fase[0]) + ruido[0];
    a[1] = -1.0f + amp[act] * 0.7f * sinf(w * t + fase[1]) + ruido[1];
    a[2] = amp[act] * 0.5f * sinf(2.0f * w * t + fase[2]) + ruido[2];
    n++;
    restantes--;
    return (int8_t)clase;
}
#endif

/* ====================== TAREA DE MUESTREO (núcleo 0) ====================== */
/* Lee UNA muestra y la guarda. Devuelve true si se completó una ventana nueva. */
static bool muestrear_una(void)
{
    float a[3];
    int8_t lbl = -1;
#if FUENTE == FUENTE_MPU6050
    mpu_leer(a);
#else
    lbl = simulada_leer(a);
#endif
    portENTER_CRITICAL(&mux);
    const uint32_t i = n_muestras % TAM;
    anillo[i][0] = a[0]; anillo[i][1] = a[1]; anillo[i][2] = a[2];
    anillo_lbl[i] = lbl;
    n_muestras++;
    const uint32_t n = n_muestras;
    portEXIT_CRITICAL(&mux);
    return n >= TAM && (n - TAM) % PASO == 0;
}

static void tareaMuestreo(void *arg)
{
    (void)arg;
    TickType_t siguiente = xTaskGetTickCount();
    for (;;) {
        vTaskDelayUntil(&siguiente, pdMS_TO_TICKS(PERIODO_MS));   /* 50 Hz exactos */
        if (muestrear_una() && tarea_inferencia)
            xTaskNotifyGive(tarea_inferencia);        /* avisa: hay ventana nueva */
    }
}

/* ============================ UTILIDADES ============================ */
static void imprimir_serial(const char *s) { Serial.print(s); }
static uint32_t micros_u32(void) { return (uint32_t)micros(); }

/* Copia el buffer circular en orden cronológico (t=0 la más antigua) */
static uint32_t copiar_ventana(void)
{
    portENTER_CRITICAL(&mux);
    const uint32_t n = n_muestras;
    const uint32_t ini = n % TAM;                 /* posición de la muestra más antigua */
    for (int t = 0; t < TAM; t++) {
        const uint32_t j = (ini + t) % TAM;
        ventana[t * 3 + 0] = anillo[j][0];
        ventana[t * 3 + 1] = anillo[j][1];
        ventana[t * 3 + 2] = anillo[j][2];
        ventana_lbl[t] = anillo_lbl[j];
    }
    portEXIT_CRITICAL(&mux);
    return n;
}

/* Etiqueta mayoritaria de la ventana (si >= 80 %, como al entrenar) */
static int etiqueta_real(void)
{
    int cuenta[ML_N_CLASES] = {0};
    for (int t = 0; t < TAM; t++)
        if (ventana_lbl[t] >= 0) cuenta[ventana_lbl[t]]++;
    int k = 0;
    for (int c = 1; c < ML_N_CLASES; c++) if (cuenta[c] > cuenta[k]) k = c;
    return (cuenta[k] >= TAM * 8 / 10) ? k : -1;
}

/* ================================ SETUP ================================ */
void setup()
{
    Serial.begin(115200);
    delay(1500);
    Serial.println("\n==============================================");
    Serial.println(" Inferencia de actividad - ESP32-S3");
    Serial.printf(" Ventana %d muestras a %d Hz, prediccion cada %d muestras\n",
                  TAM, ML_FS, PASO);
    Serial.println("==============================================");

#if AUTOPRUEBA_AL_INICIAR
    ml_autoprueba(imprimir_serial, micros_u32);
#endif

#if FUENTE == FUENTE_MPU6050
    if (!mpu_iniciar()) {
        Serial.println("[ERROR] No responde el MPU-6050. Revisa SDA/SCL/alimentacion.");
        while (true) delay(1000);
    }
    Serial.println("Fuente: MPU-6050");
#else
    Serial.println("Fuente: SIMULADA (cambia FUENTE a FUENTE_MPU6050 para el sensor real)");
#endif

    tarea_inferencia = xTaskGetCurrentTaskHandle();   /* loop() corre en esta tarea */
    xTaskCreatePinnedToCore(tareaMuestreo, "muestreo", 4096, NULL,
                            configMAX_PRIORITIES - 2, NULL, 0);
    Serial.println("Esperando la primera ventana (2 s)...\n");
}

/* ============================ LOOP (núcleo 1) ============================ */
void loop()
{
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);          /* duerme hasta que haya ventana */
    const uint32_t n = copiar_ventana();
    const int real = etiqueta_real();
    char linea[256];
    int len = snprintf(linea, sizeof(linea), "[%7.2f s]", n / (float)ML_FS);
    if (real >= 0) len += snprintf(linea + len, sizeof(linea) - len, " real=%-8s|",
                                   ml_nombre_clase(real));
    uint32_t t0, t_clas = 0, t_cnn = 0, t_lstm = 0, t_reg = 0;
    int votos[ML_N_CLASES] = {0};

    /* --- Regresión: evaluar el pronóstico anterior con lo que llegó --- */
#if USAR_REGRESION
    if (hay_pronostico && PASO >= REG_HORIZONTE) {
        /* el futuro pronosticado hace PASO muestras empieza en ventana[TAM-PASO] */
        double mae = 0, mae_base = 0;
        const float *ultimo = &ventana[(TAM - PASO - 1) * 3];
        for (int k = 0; k < REG_HORIZONTE; k++)
            for (int e = 0; e < 3; e++) {
                const float r = ventana[(TAM - PASO + k) * 3 + e];
                mae += fabsf(r - pronostico[k * 3 + e]);
                mae_base += fabsf(r - ultimo[e]);
            }
        suma_mae += mae / (REG_HORIZONTE * 3);
        suma_mae_base += mae_base / (REG_HORIZONTE * 3);
        n_pronosticos++;
    }
#endif

    /* --- Clasificadores clásicos --- */
#if USAR_CLASICOS
    t0 = micros();
    ml_caracteristicas(ventana, feat);
    ml_escalar(feat, fe);
    const int c_nb = ml_naive_bayes(fe, NULL), c_rf = ml_random_forest(fe, NULL), c_svm = ml_svm(fe);  /* Tarea 2: sin Árbol ni KNN */
    t_clas = micros() - t0;
    votos[c_nb]++; votos[c_rf]++; votos[c_svm]++;
    len += snprintf(linea + len, sizeof(linea) - len, " NB=%s RF=%s SVM=%s",
                    ml_nombre_clase(c_nb), ml_nombre_clase(c_rf), ml_nombre_clase(c_svm));
#endif

    /* --- Redes neuronales --- */
#if USAR_REDES
    static float p[ML_N_CLASES], emb_cnn[CNN_EMB], emb_lstm[LSTM_EMB];
    t0 = micros();
    ml_gaf(ventana, imagen);
    const int c_cnn = ml_cnn(imagen, p, emb_cnn);
    const float conf_cnn = p[c_cnn];
    t_cnn = micros() - t0;
    t0 = micros();
    const int c_lstm = ml_lstm(ventana, p, emb_lstm);
    const float conf_lstm = p[c_lstm];
    const int c_st = ml_stacking(emb_cnn, emb_lstm, p);     /* reutiliza embeddings */
    t_lstm = micros() - t0;
    votos[c_cnn]++; votos[c_lstm]++; votos[c_st]++;
    len += snprintf(linea + len, sizeof(linea) - len, " CNN=%s(%.2f) LSTM=%s(%.2f) STACK=%s(%.2f)",
                    ml_nombre_clase(c_cnn), conf_cnn, ml_nombre_clase(c_lstm), conf_lstm,
                    ml_nombre_clase(c_st), p[c_st]);
#endif

    int ganador = 0;
    for (int c = 1; c < ML_N_CLASES; c++) if (votos[c] > votos[ganador]) ganador = c;
    Serial.printf("%s || VOTO: %s\n", linea, ml_nombre_clase(ganador));

#if USAR_REGRESION
    t0 = micros();
    ml_regresion(ventana, pronostico);
    t_reg = micros() - t0;
    hay_pronostico = true;
    float m[3] = {0, 0, 0};
    for (int k = 0; k < REG_HORIZONTE; k++)
        for (int e = 0; e < 3; e++) m[e] += pronostico[k * 3 + e] / REG_HORIZONTE;
    Serial.printf("            pronostico prox. %d muestras: ax=%+.2f ay=%+.2f az=%+.2f g",
                  REG_HORIZONTE, m[0], m[1], m[2]);
    if (n_pronosticos)
        Serial.printf("  | MAE=%.3f g (persistencia %.3f g)", suma_mae / n_pronosticos,
                      suma_mae_base / n_pronosticos);
    Serial.println();
#endif
    Serial.printf("            tiempos [ms]: clasicos=%.2f  cnn=%.2f  lstm+stack=%.2f  regresion=%.2f\n",
                  t_clas / 1000.0f, t_cnn / 1000.0f, t_lstm / 1000.0f, t_reg / 1000.0f);
}
