#include <stdio.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdatomic.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "driver/i2c_master.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_random.h"
#include "tcp_cliente.h"
#include "fifo_parser.h"
#include "bmi270_config.h"
/* [AGREGADO Tarea 2] inferencia en el ESP32 con los modelos del curso (entrenamiento/esp32/entrenar.sh) */
#include "esp_system.h"
#include "esp_heap_caps.h"
#include "nvs.h"
#include "ml_inferencia.h"
#include "ml_autoprueba.h"

/* 1 = en modo ESP32 también se envían las muestras (para graficar la señal en el panel).
 * 0 = cumplir RF9 al pie de la letra: en modo ESP32 se envía SOLO clase, confianza y tiempo. */
#define ENVIAR_MUESTRAS_EN_MODO_ESP32 1
/* "Quieto" digital (sin muestras de entrenamiento): si la desviación estándar de |a| en la ventana
 * es menor que este umbral, se responde "quieto" sin ejecutar el modelo. En el dataset la ventana
 * más tranquila de caminar tiene 0,043 g; el sensor quieto tiene ~0,005 g. 0 = desactivado. */
#define UMBRAL_QUIETO_G 0.03f
#define HZ_TAREA2 200            /* el dataset se grabó a 200 Hz y se bajó a 50 Hz promediando 4 */

#define BATCH 64
#define QUEUE_BLOCKS 64
static const char *TAG = "FIFO_IMU";
static i2c_master_dev_handle_t imu;
static esp_err_t rd(uint8_t reg, uint8_t *dst, size_t n) {
    return i2c_master_transmit_receive(imu, &reg, 1, dst, n, 100);
}
static esp_err_t wr(uint8_t reg, const uint8_t *src, size_t n) {
    if (n > 32) return ESP_ERR_INVALID_SIZE;
    uint8_t b[33]; b[0] = reg; memcpy(b + 1, src, n);
    return i2c_master_transmit(imu, b, n + 1, 100);
}
static esp_err_t wr1(uint8_t reg, uint8_t v) { return wr(reg, &v, 1); }

/* ===================== [AGREGADO Tarea 2] INFERENCIA EN EL ESP32 =====================
 * Las muestras crudas del FIFO (±8 g -> 4096 LSB/g) se convierten a g y se promedian de a
 * HZ/50 (200 Hz -> 4) para obtener 50 Hz, igual que en convertir_datos.py. Cada 50 muestras
 * nuevas (1 s) se clasifica la ventana de 100 muestras (2 s) con el modelo activo. */
static const char *const NOMBRES_MODELO[] = {"NB", "RF", "SVM", "CNN", "LSTM", "STACKING"};   /* los 6 del enunciado */
#define N_MODELOS 6
static volatile int modelo_activo = 1;          /* Random Forest: el que mejor generaliza por sujeto (F1 0,92) */
typedef struct { float v[ML_TAM_VENTANA * 3]; } ventana_t;
typedef struct { int clase; float conf; uint32_t t_us; int modelo; } pred_t;
static QueueHandle_t cola_ventanas, cola_pred;
static struct {
    bool activo; int decim, n_acum; float acum[3];
    float anillo[ML_TAM_VENTANA][3]; uint32_t n;
} inf;

static void inf_reiniciar(bool activo, int hz) {
    memset(&inf, 0, sizeof(inf));
    inf.decim = hz / ML_FS > 0 ? hz / ML_FS : 1;
    inf.activo = activo;
}

/* Se llama desde la tarea lectora con cada muestra cruda */
static void inf_muestra(const int16_t xyz[3]) {
    if (!inf.activo) return;
    for (int e = 0; e < 3; e++) inf.acum[e] += xyz[e] / 4096.0f;    /* a g (rango ±8 g) */
    if (++inf.n_acum < inf.decim) return;
    const uint32_t i = inf.n % ML_TAM_VENTANA;
    for (int e = 0; e < 3; e++) { inf.anillo[i][e] = inf.acum[e] / inf.decim; inf.acum[e] = 0; }
    inf.n_acum = 0; inf.n++;
    if (inf.n >= ML_TAM_VENTANA && (inf.n - ML_TAM_VENTANA) % (ML_FS) == 0) {
        static ventana_t w;
        for (int t = 0; t < ML_TAM_VENTANA; t++) {
            const uint32_t j = (inf.n + t) % ML_TAM_VENTANA;          /* la más antigua primero */
            w.v[t * 3] = inf.anillo[j][0]; w.v[t * 3 + 1] = inf.anillo[j][1]; w.v[t * 3 + 2] = inf.anillo[j][2];
        }
        xQueueOverwrite(cola_ventanas, &w);
    }
}

static void autoprueba_imprimir(const char *t) { printf("%s", t); }
static uint32_t autoprueba_micros(void) { return (uint32_t)esp_timer_get_time(); }

static void tarea_inferencia(void *arg) {
    (void)arg;
    static ventana_t w;
    static float feat[ML_N_FEAT], fe[ML_N_FEAT], img[ML_TAM_IMAGEN], p[ML_N_CLASES];
    static float emb_cnn[CNN_EMB], emb_lstm[LSTM_EMB];
    /* Autoprueba C vs Python al arrancar (ver monitor serie): debe terminar en "0 discrepancias" */
    ml_autoprueba(autoprueba_imprimir, autoprueba_micros);
    for (;;) {
        if (xQueueReceive(cola_ventanas, &w, portMAX_DELAY) != pdTRUE) continue;
        const int m = modelo_activo;
        int c = 0; float conf = 1.0f;          /* la SVM del curso no da probabilidad */
        const int64_t t0 = esp_timer_get_time();
        float suma = 0, suma2 = 0;             /* regla "quieto": desviación de |a| en la ventana */
        for (int t = 0; t < ML_TAM_VENTANA; t++) {
            const float *a = &w.v[t * 3];
            const float mg = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
            suma += mg; suma2 += mg * mg;
        }
        const float media = suma / ML_TAM_VENTANA, var = suma2 / ML_TAM_VENTANA - media * media;
        if (UMBRAL_QUIETO_G > 0 && var < UMBRAL_QUIETO_G * UMBRAL_QUIETO_G) c = -1;   /* quieto */
        else switch (m) {
            case 0: ml_caracteristicas(w.v, feat); ml_escalar(feat, fe); c = ml_naive_bayes(fe, p); conf = p[c]; break;
            case 1: ml_caracteristicas(w.v, feat); ml_escalar(feat, fe); c = ml_random_forest(fe, p); conf = p[c]; break;
            case 2: ml_caracteristicas(w.v, feat); ml_escalar(feat, fe); c = ml_svm(fe); break;
            case 3: ml_gaf(w.v, img); c = ml_cnn(img, p, emb_cnn); conf = p[c]; break;
            case 4: c = ml_lstm(w.v, p, emb_lstm); conf = p[c]; break;
            default: ml_gaf(w.v, img); ml_cnn(img, p, emb_cnn); ml_lstm(w.v, p, emb_lstm);
                     c = ml_stacking(emb_cnn, emb_lstm, p); conf = p[c]; break;
        }
        pred_t r = {c, conf, (uint32_t)(esp_timer_get_time() - t0), m};
        xQueueSend(cola_pred, &r, 0);
        ESP_LOGI(TAG, "PRED %s conf=%.2f t=%lu us modelo=%s", c < 0 ? "quieto" : ml_nombre_clase(c), conf,
                 (unsigned long)r.t_us, NOMBRES_MODELO[m]);
    }
}

/* Frame 8: modelo activo y memoria (la GUI lo muestra) */
static bool enviar_modelo(uint32_t session) {
    char j[160];
    int n = snprintf(j, sizeof(j), "{\"modelo_activo\":\"%s\",\"heap_libre\":%u,\"heap_minimo\":%u}",
                     NOMBRES_MODELO[modelo_activo], (unsigned)esp_get_free_heap_size(),
                     (unsigned)esp_get_minimum_free_heap_size());
    return tcp_frame(8, session, j, n);
}
/* Frame 7: predicción (solo clase, confianza y tiempo de inferencia; RF9) */
static bool enviar_pred(uint32_t session, const pred_t *r) {
    char j[160];
    int n = snprintf(j, sizeof(j), "{\"clase\":\"%s\",\"conf\":%.3f,\"t_us\":%lu,\"modelo\":\"%s\"}",
                     r->clase < 0 ? "quieto" : ml_nombre_clase(r->clase), r->conf, (unsigned long)r->t_us, NOMBRES_MODELO[r->modelo]);
    return tcp_frame(7, session, j, n);
}
/* "MODELO <nombre>" o "MODELO?". Devuelve true si el comando era de modelo. */
static bool comando_modelo(const char *cmd, uint32_t session, bool *ok) {
    if (strncmp(cmd, "MODELO", 6) != 0) return false;
    if (cmd[6] == ' ') {
        for (int i = 0; i < N_MODELOS; i++)
            if (strcmp(cmd + 7, NOMBRES_MODELO[i]) == 0) {
                modelo_activo = i;
                nvs_handle_t h;                               /* queda guardado en flash */
                if (nvs_open("tarea2", NVS_READWRITE, &h) == ESP_OK) { nvs_set_i32(h, "modelo6", i); nvs_commit(h); nvs_close(h); }
            }
    }
    *ok = enviar_modelo(session);
    return true;
}

static void init_sensor(void) {
    i2c_master_bus_handle_t bus;
    i2c_master_bus_config_t cfg = {.i2c_port = I2C_NUM_0, .sda_io_num = GPIO_NUM_42,
        .scl_io_num = GPIO_NUM_2, .clk_source = I2C_CLK_SRC_DEFAULT, .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true};
    ESP_ERROR_CHECK(i2c_new_master_bus(&cfg, &bus));
    i2c_device_config_t dev = {.dev_addr_length = I2C_ADDR_BIT_LEN_7,
                             .device_address = 0x68, .scl_speed_hz = 400000};
    ESP_ERROR_CHECK(i2c_master_bus_add_device(bus, &dev, &imu));
    ESP_ERROR_CHECK(wr1(0x7E, 0xB6));
    vTaskDelay(pdMS_TO_TICKS(100));
    uint8_t id;
    ESP_ERROR_CHECK(rd(0x00, &id, 1));
    if (id != 0x24) { ESP_LOGE(TAG, "CHIP_ID=0x%02x, esperado 0x24", id); ESP_ERROR_CHECK(ESP_FAIL); }
    ESP_ERROR_CHECK(wr1(0x7C, 0));
    vTaskDelay(1);
    ESP_ERROR_CHECK(wr1(0x59, 0));
    for (size_t i = 0; i < sizeof(bmi270_config_file); i += 32) {
        size_t n = sizeof(bmi270_config_file) - i; if (n > 32) n = 32;
        uint16_t word = i / 2;
        uint8_t addr[] = {word & 0x0F, word >> 4};
        ESP_ERROR_CHECK(wr(0x5B, addr, 2));
        ESP_ERROR_CHECK(wr(0x5E, bmi270_config_file + i, n));
    }
    ESP_ERROR_CHECK(wr1(0x59, 1));
    vTaskDelay(pdMS_TO_TICKS(200));
    ESP_ERROR_CHECK(rd(0x21, &id, 1));
    if ((id & 15) != 1) { ESP_LOGE(TAG, "INIT_STATUS=%02x", id); ESP_ERROR_CHECK(ESP_FAIL); }
    ESP_ERROR_CHECK(wr1(0x7D, 0));
    ESP_LOGI(TAG, "BMI270 inicializado; FIFO acelerometro, I2C 400 kHz");
}

static bool configurar(int hz) {
    uint8_t odr;
    switch (hz) {
        case 25: odr=6; break; case 50: odr=7; break; case 100: odr=8; break;
        case 200: odr=9; break; case 400: odr=10; break;
        case 800: odr=11; break; case 1600: odr=12; break; default: return false;
    }
    uint8_t conf[] = {0xA0 | odr, 2}; /* +/-8g, filtro normal */
    if (wr1(0x7D, 0) != ESP_OK || wr1(0x49, 0x10) != ESP_OK ||
        wr(0x40, conf, 2) != ESP_OK || wr1(0x45, 0x80) != ESP_OK ||
        wr1(0x48, 0) != ESP_OK || wr1(0x7E, 0xB0) != ESP_OK) return false;
    vTaskDelay(1);
    uint8_t check[2], err;
    if (rd(0x40, check, 2) != ESP_OK || memcmp(conf, check, 2) != 0 ||
        rd(0x02, &err, 1) != ESP_OK || (err & 0x9D)) return false;
    /* Mantener suspendido hasta que la tarea lectora este preparada. */
    return true;
}

typedef struct __attribute__((packed)) { uint64_t seq; int16_t x,y,z; } muestra_t;
_Static_assert(sizeof(muestra_t) == 14, "Formato binario incorrecto");
typedef struct { uint16_t n; muestra_t muestras[BATCH]; } bloque_t;
typedef struct {
    uint64_t next_seq, captured, fifo_skipped, queue_dropped;
    uint32_t skip_saturated, i2c_errors, parse_errors, fifo_errors, queue_peak;
    bool failed;
} stats_t;
typedef struct {
    QueueHandle_t queue;
    atomic_bool stop, done;
    portMUX_TYPE lock;
    stats_t published, local;
    bloque_t pending;
    int64_t last_batch;
} captura_t;

static void publish(captura_t *c) {
    portENTER_CRITICAL(&c->lock); c->published = c->local; portEXIT_CRITICAL(&c->lock);
}
static stats_t snapshot(captura_t *c) {
    stats_t s; portENTER_CRITICAL(&c->lock); s = c->published; portEXIT_CRITICAL(&c->lock); return s;
}
static void vaciar(captura_t *c) {
    if (!c->pending.n) return;
    if (xQueueSend(c->queue, &c->pending, 0) != pdTRUE) c->local.queue_dropped += c->pending.n;
    uint32_t used = uxQueueMessagesWaiting(c->queue);
    if (used > c->local.queue_peak) c->local.queue_peak = used;
    c->pending.n = 0; c->last_batch = esp_timer_get_time();
}
static void accept_acc(void *arg, const uint8_t *raw) {
    captura_t *c = arg;
    uint64_t seq = c->local.next_seq++;
    if (!raw) return;
    muestra_t *m = &c->pending.muestras[c->pending.n++];
    m->seq = seq;
    m->x = (int16_t)(raw[0] | ((uint16_t)raw[1] << 8));
    m->y = (int16_t)(raw[2] | ((uint16_t)raw[3] << 8));
    m->z = (int16_t)(raw[4] | ((uint16_t)raw[5] << 8));
    { const int16_t xyz[3] = {m->x, m->y, m->z}; inf_muestra(xyz); }   /* [AGREGADO] inferencia en el ESP32 */
    c->local.captured++;
    if (c->pending.n == BATCH) vaciar(c);
}
static int drenar_fifo(captura_t *c) {
    uint8_t len[2], data[512];
    if (rd(0x24, len, 2) != ESP_OK) { c->local.i2c_errors++; return -1; }
    size_t n = len[0] | ((len[1] & 0x3F) << 8);
    if (!n) return 0;
    /* Skip frame no consume espacio FIFO: reservar 2 bytes adicionales. */
    n += 2; if (n > sizeof(data)) n = sizeof(data);
    if (rd(0x26, data, n) != ESP_OK) { c->local.i2c_errors++; return -1; }
    fifo_result_t r = fifo_parse(data, n, accept_acc, c);
    c->local.fifo_skipped += r.skipped;
    c->local.skip_saturated += r.saturated_skips;
    c->local.parse_errors += r.malformed;
    if (r.malformed) return -1;
    return 1;
}
static void lector(void *arg) {
    captura_t *c = arg;
    bool frozen = false;
    c->last_batch = esp_timer_get_time();
    if (wr1(0x49, 0x50) != ESP_OK || wr1(0x7D, 4) != ESP_OK) {
        c->local.i2c_errors++; c->local.failed = true;
    }
    int64_t last_check = 0;
    while (!c->local.failed) {
        if (atomic_load(&c->stop) && !frozen) {
            /* En header mode suspender el acelerometro conserva el FIFO. */
            if (wr1(0x7D, 0) != ESP_OK) { c->local.i2c_errors++; c->local.failed = true; break; }
            frozen = true;
        }
        int r = drenar_fifo(c);
        if (r < 0) { c->local.failed = true; break; }
        int64_t now = esp_timer_get_time();
        if (now - last_check > 100000) {
            uint8_t err;
            if (rd(0x02, &err, 1) != ESP_OK) { c->local.i2c_errors++; c->local.failed = true; break; }
            if (err & 0x40) c->local.fifo_errors++;
            if (err & 0x9D) { c->local.failed = true; break; }
            last_check = now;
        }
        if (now - c->last_batch >= 20000) vaciar(c);
        publish(c);
        if (frozen && r == 0) break;
        /* Leer por tandas incluso cuando queda una muestra recien llegada.
         * Evita perseguir el FIFO byte a byte y saturar el bus a 1600 Hz. */
        if (!frozen) vTaskDelay(1);
    }
    if (!frozen && wr1(0x7D, 0) != ESP_OK) { c->local.i2c_errors++; c->local.failed = true; }
    vaciar(c); publish(c);
    atomic_store(&c->done, true);
    vTaskDelete(NULL);
}

static bool informe(uint8_t tipo, uint32_t session, captura_t *c, uint64_t tx) {
    stats_t s = snapshot(c);
    bool exact = !s.skip_saturated && !s.i2c_errors && !s.parse_errors && !s.fifo_errors;
    char json[640];
    int n = snprintf(json, sizeof(json),
        "{\"produced\":%llu,\"captured\":%llu,\"tx\":%llu,\"fifo_skipped\":%llu,"
        "\"queue_dropped\":%llu,\"skip_saturated\":%lu,\"i2c_errors\":%lu,"
        "\"parse_errors\":%lu,\"fifo_errors\":%lu,\"queue_peak\":%lu,"
        "\"loss_exact\":%s,\"complete\":%s}",
        (unsigned long long)s.next_seq, (unsigned long long)s.captured, (unsigned long long)tx,
        (unsigned long long)s.fifo_skipped, (unsigned long long)s.queue_dropped,
        (unsigned long)s.skip_saturated, (unsigned long)s.i2c_errors,
        (unsigned long)s.parse_errors, (unsigned long)s.fifo_errors, (unsigned long)s.queue_peak,
        exact ? "true" : "false", s.failed ? "false" : "true");
    if (tipo == 4) ESP_LOGI(TAG, "END %s", json);
    return n > 0 && n < sizeof(json) && tcp_frame(tipo, session, json, n);
}
static bool sesion(int hz, bool modo_esp32) {
    captura_t c = {.lock = portMUX_INITIALIZER_UNLOCKED};
    atomic_init(&c.stop, false); atomic_init(&c.done, false);
    c.queue = xQueueCreate(QUEUE_BLOCKS, sizeof(bloque_t));
    uint32_t session = esp_random();
    if (!c.queue) {
        const char *e = "{\"error\":\"Sin memoria para cola\"}";
        return tcp_frame(5, session, e, strlen(e));
    }
    char start[160];
    const bool muestras = !modo_esp32 || ENVIAR_MUESTRAS_EN_MODO_ESP32;
    int n = snprintf(start, sizeof(start), "{\"hz\":%d,\"range_g\":8,\"sample_bytes\":14,\"batch_max\":64,"
                     "\"modo\":\"%s\",\"muestras\":%s}", hz, modo_esp32 ? "esp32" : "raspi", muestras ? "true" : "false");
    inf_reiniciar(modo_esp32, hz);
    xQueueReset(cola_pred);
    bool ok = tcp_frame(1, session, start, n);
    if (!ok) { vQueueDelete(c.queue); return false; }
    if (xTaskCreatePinnedToCore(lector, "bmi_fifo", 6144, &c, 6, NULL, 1) != pdPASS) {
        vQueueDelete(c.queue);
        const char *error = "{\"error\":\"No se pudo crear lector\"}";
        return tcp_frame(5, session, error, strlen(error));
    }
    uint64_t tx = 0;
    int64_t status_at = esp_timer_get_time(), stop_at = 0;
    while (true) {
        char cmd[96]; int r;
        while ((r = tcp_comando(cmd, sizeof(cmd), false)) > 0) {
            if (strcmp(cmd, "STOP") == 0) atomic_store(&c.stop, true);
            else if (comando_modelo(cmd, session, &ok) && !ok) break;
        }
        if (!ok) break;
        pred_t pr;
        while (xQueueReceive(cola_pred, &pr, 0) == pdTRUE)
            if (!(ok = enviar_pred(session, &pr))) break;
        if (!ok) break;
        if (r == -1) { ok = false; break; }
        if (atomic_load(&c.stop) && !stop_at) stop_at = esp_timer_get_time();
        if (stop_at && esp_timer_get_time() - stop_at > 5000000) { ok = false; break; }
        if (atomic_load(&c.done) && uxQueueMessagesWaiting(c.queue) == 0) break;
        bloque_t block;
        if (xQueueReceive(c.queue, &block, 1) == pdTRUE) {
            if (muestras) {
                if (!tcp_frame(2, session, block.muestras, block.n * sizeof(muestra_t))) { ok = false; break; }
                tx += block.n;
            }
        }
        if (esp_timer_get_time() - status_at > 1000000) {
            if (!informe(3, session, &c, tx)) { ok = false; break; }
            status_at = esp_timer_get_time();
        }
    }
    atomic_store(&c.stop, true);
    while (!atomic_load(&c.done)) vTaskDelay(1);
    inf_reiniciar(false, hz);
    if (ok) ok = informe(4, session, &c, tx);
    vQueueDelete(c.queue);
    return ok;
}

void app_main(void) {
    cola_ventanas = xQueueCreate(1, sizeof(ventana_t));
    cola_pred = xQueueCreate(4, sizeof(pred_t));
    xTaskCreatePinnedToCore(tarea_inferencia, "inferencia", 12288, NULL, 4, NULL, 0);
    init_sensor(); wifi_iniciar();
    nvs_handle_t h; int32_t guardado;
    if (nvs_open("tarea2", NVS_READONLY, &h) == ESP_OK) {
        if (nvs_get_i32(h, "modelo6", &guardado) == ESP_OK && guardado >= 0 && guardado < N_MODELOS) modelo_activo = guardado;
        nvs_close(h);
    }
    ESP_LOGI(TAG, "Modelo activo en el ESP32: %s", NOMBRES_MODELO[modelo_activo]);
    while (true) {
        if (!tcp_conectar()) { vTaskDelay(pdMS_TO_TICKS(2000)); continue; }
        const char *hello = "{\"protocol\":\"IMU2\",\"version\":1,\"sensor\":\"BMI270-ACC-FIFO\"}";
        bool ok = tcp_frame(6, 0, hello, strlen(hello)) && enviar_modelo(0);
        while (ok) {
            char cmd[96], extra[2];
            int r = tcp_comando(cmd, sizeof(cmd), true);
            if (r == -1) break;
            if (r <= 0 || strcmp(cmd, "STOP") == 0) continue;
            if (comando_modelo(cmd, 0, &ok)) continue;
            int hz; char modo[8] = "", extra2[2];
            /* "START <hz>" = captura / inferencia en Raspberry;  "START <hz> ESP32" = inferencia en el ESP32 */
            int k = sscanf(cmd, "START %d %7s %1s", &hz, modo, extra2);
            (void)extra;
            if ((k == 1 || (k == 2 && strcmp(modo, "ESP32") == 0)) && configurar(hz)) ok = sesion(hz, k == 2);
            else {
                const char *e = "{\"error\":\"START invalido o configuracion sensor fallida\"}";
                ok = tcp_frame(5, 0, e, strlen(e));
            }
        }
        tcp_desconectar(); vTaskDelay(pdMS_TO_TICKS(1000));
    }
}
