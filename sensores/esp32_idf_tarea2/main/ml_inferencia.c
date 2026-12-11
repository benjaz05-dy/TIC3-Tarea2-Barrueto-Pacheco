/* =====================================================================
 * ml_inferencia.c  -  Implementación de la inferencia (C99, sin malloc)
 * =====================================================================
 * Cada función reproduce lo que hacen scikit-learn / Keras en Python.
 * Los parámetros (pesos, umbrales, ...) vienen de modelos_esp32.h,
 * generado por 05_entrenar_esp32.py.
 * ===================================================================== */
#include <math.h>
#include <string.h>
#include <float.h>

#include "ml_inferencia.h"
#include "modelos_esp32.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define N ML_TAM_VENTANA
#define NC ML_N_CLASES
#define MAX(a, b) ((a) > (b) ? (a) : (b))

/* Comprobaciones en tiempo de compilación */
typedef char verif_n_feat[(ML_N_FEAT == 35) ? 1 : -1];   /* el C calcula 35 features */

const char *ml_nombre_clase(int c)
{
    return (c >= 0 && c < NC) ? ML_CLASES[c] : "?";
}

/* ---------------------------------------------------------------------
 * Utilidades
 * ------------------------------------------------------------------- */
static int argmax(const float *v, int n)
{
    int k = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[k]) k = i;            /* primer máximo, igual que numpy */
    return k;
}

static void softmax(float *v, int n)
{
    float m = v[argmax(v, n)], s = 0.0f;
    for (int i = 0; i < n; i++) { v[i] = expf(v[i] - m); s += v[i]; }
    for (int i = 0; i < n; i++) v[i] /= s;
}

static inline float sigmoide(float x) { return 1.0f / (1.0f + expf(-x)); }

/* Capa densa: out[j] = b[j] + sum_i in[i] * W[i][j]   (W como en Keras: entradas x salidas) */
static void densa(const float *in, int n_in, const float *W, const float *b,
                  float *out, int n_out, int relu)
{
    for (int j = 0; j < n_out; j++) out[j] = b[j];
    for (int i = 0; i < n_in; i++) {
        const float x = in[i];
        const float *fila = &W[i * n_out];
        for (int j = 0; j < n_out; j++) out[j] += x * fila[j];
    }
    if (relu)
        for (int j = 0; j < n_out; j++) if (out[j] < 0.0f) out[j] = 0.0f;
}

/* ---------------------------------------------------------------------
 * 1) CARACTERÍSTICAS  (igual que extraer_caracteristicas() del script 01)
 *    Por canal (x, y, z, magnitud): media, std, min, max, rango, rms,
 *    frecuencia dominante y energía espectral; y 3 correlaciones.
 * ------------------------------------------------------------------- */
static float tabla_cos[N], tabla_sin[N];
static int tablas_listas = 0;

static void preparar_tablas(void)
{
    for (int i = 0; i < N; i++) {
        tabla_cos[i] = (float)cos(2.0 * M_PI * i / N);
        tabla_sin[i] = (float)sin(2.0 * M_PI * i / N);
    }
    tablas_listas = 1;
}

void ml_caracteristicas(const float *v, float feat[ML_N_FEAT])
{
    static float canal[N];
    if (!tablas_listas) preparar_tablas();
    int f = 0;

    for (int c = 0; c < 4; c++) {
        /* canal c: 0=x, 1=y, 2=z, 3=magnitud */
        for (int t = 0; t < N; t++) {
            if (c < 3) canal[t] = v[t * 3 + c];
            else canal[t] = sqrtf(v[t * 3] * v[t * 3] + v[t * 3 + 1] * v[t * 3 + 1] +
                                  v[t * 3 + 2] * v[t * 3 + 2]);
        }
        double suma = 0, suma2 = 0;
        float mn = canal[0], mx = canal[0];
        for (int t = 0; t < N; t++) {
            suma += canal[t];
            suma2 += (double)canal[t] * canal[t];
            if (canal[t] < mn) mn = canal[t];
            if (canal[t] > mx) mx = canal[t];
        }
        const double media = suma / N;
        double var = 0;
        for (int t = 0; t < N; t++) var += (canal[t] - media) * (canal[t] - media);

        /* DFT real de (s - media), bins 0..N/2 (como np.fft.rfft) */
        float mejor_mag = -1.0f, energia = 0.0f;
        int mejor_k = 0;
        for (int k = 0; k <= N / 2; k++) {
            float re = 0.0f, im = 0.0f;
            int idx = 0;                            /* (k*t) mod N sin multiplicar */
            for (int t = 0; t < N; t++) {
                const float x = canal[t] - (float)media;
                re += x * tabla_cos[idx];
                im -= x * tabla_sin[idx];
                idx += k; if (idx >= N) idx -= N;
            }
            const float mag2 = re * re + im * im;
            const float mag = sqrtf(mag2);
            energia += mag2;
            if (mag > mejor_mag) { mejor_mag = mag; mejor_k = k; }
        }

        feat[f++] = (float)media;
        feat[f++] = (float)sqrt(var / N);           /* std poblacional (ddof=0) */
        feat[f++] = mn;
        feat[f++] = mx;
        feat[f++] = mx - mn;
        feat[f++] = (float)sqrt(suma2 / N);         /* rms */
        feat[f++] = (float)mejor_k * ML_FS / N;     /* frecuencia dominante [Hz] */
        feat[f++] = energia / N;
    }

    /* Correlaciones de Pearson entre ejes: xy, xz, yz */
    double m[3] = {0, 0, 0}, cov[3][3] = {{0}};
    for (int t = 0; t < N; t++)
        for (int e = 0; e < 3; e++) m[e] += v[t * 3 + e];
    for (int e = 0; e < 3; e++) m[e] /= N;
    for (int t = 0; t < N; t++)
        for (int a = 0; a < 3; a++)
            for (int b = a; b < 3; b++)
                cov[a][b] += (v[t * 3 + a] - m[a]) * (v[t * 3 + b] - m[b]);
    const int pares[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int p = 0; p < 3; p++) {
        const int a = pares[p][0], b = pares[p][1];
        const double den = sqrt(cov[a][a] * cov[b][b]);
        feat[f++] = (den > 0) ? (float)(cov[a][b] / den) : 0.0f;   /* nan -> 0 */
    }
}

void ml_escalar(const float feat[ML_N_FEAT], float fe[ML_N_FEAT])
{
    for (int i = 0; i < ML_N_FEAT; i++) fe[i] = (feat[i] - ESC_MEDIA[i]) / ESC_ESCALA[i];
}

/* ---------------------------------------------------------------------
 * 2) CLASIFICADORES CLÁSICOS
 * ------------------------------------------------------------------- */
int ml_naive_bayes(const float fe[ML_N_FEAT], float *prob)
{
    /* log P(c) + sum_i log N(x_i; media_ci, var_ci) */
    float jll[NC];
    for (int c = 0; c < NC; c++) {
        double s = NB_LOG_PRIOR[c];
        for (int i = 0; i < ML_N_FEAT; i++) {
            const double var = NB_VAR[c * ML_N_FEAT + i];
            const double d = fe[i] - NB_MEDIA[c * ML_N_FEAT + i];
            s -= 0.5 * log(2.0 * M_PI * var) + 0.5 * d * d / var;
        }
        jll[c] = (float)s;
    }
    const int k = argmax(jll, NC);
    if (prob) { memcpy(prob, jll, sizeof(jll)); softmax(prob, NC); }
    return k;
}

/* Recorre un árbol desde 'nodo' hasta una hoja (FEATURE = -1) */
static int recorrer(const int16_t *feat, const float *umbral, const int16_t *izq,
                    const int16_t *der, int nodo, const float *x)
{
    while (feat[nodo] >= 0)
        nodo = (x[feat[nodo]] <= umbral[nodo]) ? izq[nodo] : der[nodo];
    return nodo;
}

int ml_random_forest(const float fe[ML_N_FEAT], float *prob)
{
    /* Promedio de las probabilidades de cada árbol (igual que sklearn) */
    float p[NC] = {0};
    for (int a = 0; a < RF_N_ARBOLES; a++) {
        const int hoja = recorrer(RF_FEATURE, RF_UMBRAL, RF_IZQ, RF_DER, RF_INICIO[a], fe);
        for (int c = 0; c < NC; c++) p[c] += RF_PROB[hoja * NC + c];
    }
    for (int c = 0; c < NC; c++) p[c] /= RF_N_ARBOLES;
    if (prob) memcpy(prob, p, sizeof(p));
    return argmax(p, NC);
}

int ml_svm(const float fe[ML_N_FEAT])
{
    /* Kernel RBF con cada vector de soporte y votación uno-contra-uno (libsvm) */
    static float K[SVM_N_SV];
    for (int s = 0; s < SVM_N_SV; s++) {
        float d2 = 0.0f;
        for (int i = 0; i < ML_N_FEAT; i++) {
            const float d = fe[i] - SVM_SV[s * ML_N_FEAT + i];
            d2 += d * d;
        }
        K[s] = expf(-SVM_GAMMA * d2);
    }
    int inicio[NC], votos[NC] = {0};
    inicio[0] = 0;
    for (int c = 1; c < NC; c++) inicio[c] = inicio[c - 1] + SVM_N_POR_CLASE[c - 1];

    int p = 0;
    for (int i = 0; i < NC; i++) {
        for (int j = i + 1; j < NC; j++, p++) {
            float dec = SVM_INTERCEPT[p];
            for (int s = 0; s < SVM_N_POR_CLASE[i]; s++)
                dec += SVM_COEF[(j - 1) * SVM_N_SV + inicio[i] + s] * K[inicio[i] + s];
            for (int s = 0; s < SVM_N_POR_CLASE[j]; s++)
                dec += SVM_COEF[i * SVM_N_SV + inicio[j] + s] * K[inicio[j] + s];
            votos[dec > 0 ? i : j]++;
        }
    }
    int k = 0;
    for (int c = 1; c < NC; c++) if (votos[c] > votos[k]) k = c;
    return k;
}

/* ---------------------------------------------------------------------
 * 3) IMAGEN GAF  (igual que ventana_a_imagen() del script 02)
 *    GAF[i][j] = cos(phi_i + phi_j), phi = arccos(s)
 *    Se usa la identidad cos(a+b) = cos a cos b - sin a sin b:
 *    GAF[i][j] = s_i*s_j - sqrt(1-s_i^2)*sqrt(1-s_j^2)  -> sin trigonometría
 * ------------------------------------------------------------------- */
void ml_gaf(const float *v, float img[ML_TAM_IMAGEN])
{
    const int T = ML_TAM_IMG;
    float s[ML_TAM_IMG], r[ML_TAM_IMG];
    for (int e = 0; e < 3; e++) {
        /* PAA: igual que np.array_split -> los primeros (N % T) trozos tienen 1 más */
        int ini = 0;
        for (int i = 0; i < T; i++) {
            const int largo = N / T + (i < N % T ? 1 : 0);
            float suma = 0.0f;
            for (int t = ini; t < ini + largo; t++) suma += v[t * 3 + e];
            ini += largo;
            const float mn = GAF_LIMITES[e * 2], mx = GAF_LIMITES[e * 2 + 1];
            float x = (suma / largo - mn) / (mx - mn + 1e-8f);
            if (x < 0.0f) x = 0.0f;
            if (x > 1.0f) x = 1.0f;
            s[i] = x;
            r[i] = sqrtf(1.0f - x * x);
        }
        for (int i = 0; i < T; i++)
            for (int j = 0; j < T; j++)
                img[(i * T + j) * 3 + e] = s[i] * s[j] - r[i] * r[j];
    }
}

/* ---------------------------------------------------------------------
 * 4) CNN  (Conv 3x3 'same' + ReLU + MaxPool 2x2) x 3 -> GAP -> Densa -> Softmax
 * ------------------------------------------------------------------- */
static void conv3x3_relu(const float *in, int H, int W, int cin,
                         const float *k, const float *b, int cout, float *out)
{
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            float *o = &out[(y * W + x) * cout];
            for (int co = 0; co < cout; co++) o[co] = b[co];
            for (int ky = 0; ky < 3; ky++) {
                const int iy = y + ky - 1;
                if (iy < 0 || iy >= H) continue;
                for (int kx = 0; kx < 3; kx++) {
                    const int ix = x + kx - 1;
                    if (ix < 0 || ix >= W) continue;
                    const float *px = &in[(iy * W + ix) * cin];
                    const float *kk = &k[((ky * 3 + kx) * cin) * cout];
                    for (int ci = 0; ci < cin; ci++) {
                        const float val = px[ci];
                        const float *fila = &kk[ci * cout];
                        for (int co = 0; co < cout; co++) o[co] += val * fila[co];
                    }
                }
            }
            for (int co = 0; co < cout; co++) if (o[co] < 0.0f) o[co] = 0.0f;
        }
    }
}

static void maxpool2(const float *in, int H, int W, int C, float *out)
{
    const int H2 = H / 2, W2 = W / 2;
    for (int y = 0; y < H2; y++)
        for (int x = 0; x < W2; x++)
            for (int c = 0; c < C; c++) {
                float m = in[((2 * y) * W + 2 * x) * C + c];
                float a = in[((2 * y) * W + 2 * x + 1) * C + c];
                float d = in[((2 * y + 1) * W + 2 * x) * C + c];
                float e = in[((2 * y + 1) * W + 2 * x + 1) * C + c];
                if (a > m) m = a;
                if (d > m) m = d;
                if (e > m) m = e;
                out[(y * W2 + x) * C + c] = m;
            }
}

#define T0 ML_TAM_IMG
#define TAM_A MAX(MAX(T0 * T0 * CNN_F1, (T0 / 2) * (T0 / 2) * CNN_F2), (T0 / 4) * (T0 / 4) * CNN_F3)
#define TAM_B MAX(MAX((T0 / 2) * (T0 / 2) * CNN_F1, (T0 / 4) * (T0 / 4) * CNN_F2), (T0 / 8) * (T0 / 8) * CNN_F3)
static float buf_a[TAM_A], buf_b[TAM_B];       /* ~32 KB + 8 KB con 32x32 y 8 filtros */

int ml_cnn(const float img[ML_TAM_IMAGEN], float *prob, float emb[CNN_EMB])
{
    int T = T0;
    conv3x3_relu(img, T, T, 3, CNN_C1_W, CNN_C1_B, CNN_F1, buf_a);
    maxpool2(buf_a, T, T, CNN_F1, buf_b); T /= 2;
    conv3x3_relu(buf_b, T, T, CNN_F1, CNN_C2_W, CNN_C2_B, CNN_F2, buf_a);
    maxpool2(buf_a, T, T, CNN_F2, buf_b); T /= 2;
    conv3x3_relu(buf_b, T, T, CNN_F2, CNN_C3_W, CNN_C3_B, CNN_F3, buf_a);
    maxpool2(buf_a, T, T, CNN_F3, buf_b); T /= 2;

    float gap[CNN_F3] = {0};                    /* GlobalAveragePooling2D */
    for (int p = 0; p < T * T; p++)
        for (int c = 0; c < CNN_F3; c++) gap[c] += buf_b[p * CNN_F3 + c];
    for (int c = 0; c < CNN_F3; c++) gap[c] /= (float)(T * T);

    float e[CNN_EMB], salida[NC];
    densa(gap, CNN_F3, CNN_EMB_W, CNN_EMB_B, e, CNN_EMB, 1);
    densa(e, CNN_EMB, CNN_OUT_W, CNN_OUT_B, salida, NC, 0);
    softmax(salida, NC);
    if (emb) memcpy(emb, e, sizeof(e));
    if (prob) memcpy(prob, salida, sizeof(salida));
    return argmax(salida, NC);
}

/* ---------------------------------------------------------------------
 * 5) LSTM  (una capa; compuertas i, f, g, o como en Keras)
 *    i = sig(z_i)  f = sig(z_f)  g = tanh(z_g)  o = sig(z_o)
 *    c = f*c + i*g      h = o*tanh(c)
 *    La ventana se normaliza al vuelo: (x - media) / desv
 * ------------------------------------------------------------------- */
#define LSTM_MAX_U MAX(LSTM_U, REG_U)
static float lstm_z[4 * LSTM_MAX_U], lstm_c[LSTM_MAX_U];

static void lstm_capa(const float *v, const float *media, const float *desv,
                      const float *W, const float *U, const float *B, int u, float *h)
{
    for (int j = 0; j < u; j++) { h[j] = 0.0f; lstm_c[j] = 0.0f; }
    for (int t = 0; t < N; t++) {
        float x[3];
        for (int e = 0; e < 3; e++) x[e] = (v[t * 3 + e] - media[e]) / desv[e];
        for (int j = 0; j < 4 * u; j++) lstm_z[j] = B[j];
        for (int e = 0; e < 3; e++) {
            const float *fila = &W[e * 4 * u];
            for (int j = 0; j < 4 * u; j++) lstm_z[j] += x[e] * fila[j];
        }
        for (int i = 0; i < u; i++) {
            const float hi = h[i];
            const float *fila = &U[i * 4 * u];
            for (int j = 0; j < 4 * u; j++) lstm_z[j] += hi * fila[j];
        }
        for (int j = 0; j < u; j++) {
            const float ig = sigmoide(lstm_z[j]);
            const float fg = sigmoide(lstm_z[u + j]);
            const float gg = tanhf(lstm_z[2 * u + j]);
            const float og = sigmoide(lstm_z[3 * u + j]);
            lstm_c[j] = fg * lstm_c[j] + ig * gg;
            h[j] = og * tanhf(lstm_c[j]);
        }
    }
}

int ml_lstm(const float *v, float *prob, float emb[LSTM_EMB])
{
    float h[LSTM_U], e[LSTM_EMB], salida[NC];
    lstm_capa(v, RED_MEDIA, RED_DESV, LSTM_KERNEL, LSTM_REC, LSTM_BIAS, LSTM_U, h);
    densa(h, LSTM_U, LSTM_EMB_W, LSTM_EMB_B, e, LSTM_EMB, 1);
    densa(e, LSTM_EMB, LSTM_OUT_W, LSTM_OUT_B, salida, NC, 0);
    softmax(salida, NC);
    if (emb) memcpy(emb, e, sizeof(e));
    if (prob) memcpy(prob, salida, sizeof(salida));
    return argmax(salida, NC);
}

int ml_stacking(const float emb_cnn[CNN_EMB], const float emb_lstm[LSTM_EMB], float *prob)
{
    float concat[CNN_EMB + LSTM_EMB], d[STACK_DENSA], salida[NC];
    memcpy(concat, emb_cnn, sizeof(float) * CNN_EMB);
    memcpy(concat + CNN_EMB, emb_lstm, sizeof(float) * LSTM_EMB);
    densa(concat, CNN_EMB + LSTM_EMB, STACK_D1_W, STACK_D1_B, d, STACK_DENSA, 1);
    densa(d, STACK_DENSA, STACK_OUT_W, STACK_OUT_B, salida, NC, 0);
    softmax(salida, NC);
    if (prob) memcpy(prob, salida, sizeof(salida));
    return argmax(salida, NC);
}

/* ---------------------------------------------------------------------
 * 6) REGRESIÓN: LSTM -> Densa(ReLU) -> Densa lineal -> desnormalizar
 * ------------------------------------------------------------------- */
void ml_regresion(const float *v, float salida[REG_HORIZONTE * 3])
{
    float h[REG_U], d[REG_DENSA];
    lstm_capa(v, REG_MEDIA, REG_DESV, REG_LSTM_KERNEL, REG_LSTM_REC, REG_LSTM_BIAS, REG_U, h);
    densa(h, REG_U, REG_D1_W, REG_D1_B, d, REG_DENSA, 1);
    densa(d, REG_DENSA, REG_OUT_W, REG_OUT_B, salida, REG_HORIZONTE * 3, 0);
    for (int k = 0; k < REG_HORIZONTE; k++)
        for (int e = 0; e < 3; e++)
            salida[k * 3 + e] = salida[k * 3 + e] * REG_DESV[e] + REG_MEDIA[e];
}
