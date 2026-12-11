/* ml_autoprueba.c - Verifica que el C reproduce a Python con las ventanas de TEST */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "ml_autoprueba.h"
#include "ml_inferencia.h"
#include "vectores_prueba.h"

#define TOL_PROB 1e-3f      /* diferencia máxima aceptada en probabilidades */
#define TOL_REG 1e-3f       /* diferencia máxima aceptada en la regresión [g] */

enum { M_FEAT, M_NB, M_RF, M_SVM, M_GAF, M_CNN, M_LSTM, M_STACK, M_REG, M_TOTAL };
static const char *const NOMBRES[M_TOTAL] = {
    "caracteristicas", "Naive Bayes", "Random Forest", "SVM RBF",
    "imagen GAF", "CNN", "LSTM", "Stacking", "Regresion LSTM"};

int ml_autoprueba(void (*imprimir)(const char *), uint32_t (*micros)(void))
{
    static float feat[ML_N_FEAT], fe[ML_N_FEAT], img[ML_TAM_IMAGEN];
    float prob[ML_N_CLASES], emb_c[CNN_EMB], emb_l[LSTM_EMB], reg[REG_HORIZONTE * 3];
    uint32_t t_us[M_TOTAL] = {0};
    int coincide[M_TOTAL] = {0}, aciertos[M_TOTAL] = {0};
    float dif_max[M_TOTAL] = {0};
    char linea[160];
    int errores = 0;
    uint32_t t0;

    imprimir("\n=== AUTOPRUEBA: C vs Python (ventanas de TEST) ===\n");
    for (int n = 0; n < VP_N; n++) {
        const float *v = &VP_VENTANAS[n * ML_TAM_VENTANA * 3];
        const int real = VP_REAL[n];

        t0 = micros(); ml_caracteristicas(v, feat); ml_escalar(feat, fe); t_us[M_FEAT] += micros() - t0;
        for (int i = 0; i < ML_N_FEAT; i++) {
            const float ref = VP_FEAT[n * ML_N_FEAT + i];
            const float d = fabsf(feat[i] - ref) / (fabsf(ref) > 1.0f ? fabsf(ref) : 1.0f);
            if (d > dif_max[M_FEAT]) dif_max[M_FEAT] = d;
        }
        coincide[M_FEAT]++;   /* informativo: se reporta la diferencia relativa máxima */

        /* --- Clásicos: la clase debe ser IDÉNTICA a la de sklearn --- */
        struct { int id; int (*f)(const float *); const uint8_t *ref; } cl[] = {
            {M_SVM, ml_svm, VP_SVM}};
        int c;
        t0 = micros(); c = ml_naive_bayes(fe, NULL); t_us[M_NB] += micros() - t0;
        coincide[M_NB] += (c == VP_NB[n]); aciertos[M_NB] += (c == real);
        t0 = micros(); c = ml_random_forest(fe, NULL); t_us[M_RF] += micros() - t0;
        coincide[M_RF] += (c == VP_RF[n]); aciertos[M_RF] += (c == real);
        for (unsigned k = 0; k < sizeof(cl) / sizeof(cl[0]); k++) {
            t0 = micros(); c = cl[k].f(fe); t_us[cl[k].id] += micros() - t0;
            coincide[cl[k].id] += (c == cl[k].ref[n]); aciertos[cl[k].id] += (c == real);
        }

        /* --- Redes: misma clase y probabilidades casi iguales --- */
        t0 = micros(); ml_gaf(v, img); t_us[M_GAF] += micros() - t0;
        coincide[M_GAF]++;

        struct { int id; const float *ref; } rd[] = {
            {M_CNN, VP_PROB_CNN}, {M_LSTM, VP_PROB_LSTM}, {M_STACK, VP_PROB_STACK}};
        for (unsigned k = 0; k < 3; k++) {
            t0 = micros();
            if (rd[k].id == M_CNN) c = ml_cnn(img, prob, emb_c);
            else if (rd[k].id == M_LSTM) c = ml_lstm(v, prob, emb_l);
            else c = ml_stacking(emb_c, emb_l, prob);
            t_us[rd[k].id] += micros() - t0;
            const float *ref = &rd[k].ref[n * ML_N_CLASES];
            int ref_c = 0;
            float d = 0;
            for (int j = 0; j < ML_N_CLASES; j++) {
                if (ref[j] > ref[ref_c]) ref_c = j;
                if (fabsf(prob[j] - ref[j]) > d) d = fabsf(prob[j] - ref[j]);
            }
            if (d > dif_max[rd[k].id]) dif_max[rd[k].id] = d;
            coincide[rd[k].id] += (c == ref_c && d < TOL_PROB);
            aciertos[rd[k].id] += (c == real);
        }
    }

    /* --- Regresión --- */
    for (int n = 0; n < VP_REG_N; n++) {
        t0 = micros(); ml_regresion(&VP_REG_VENTANAS[n * ML_TAM_VENTANA * 3], reg);
        t_us[M_REG] += micros() - t0;
        float d = 0;
        for (int j = 0; j < REG_HORIZONTE * 3; j++) {
            const float e = fabsf(reg[j] - VP_REG_SALIDA[n * REG_HORIZONTE * 3 + j]);
            if (e > d) d = e;
        }
        if (d > dif_max[M_REG]) dif_max[M_REG] = d;
        coincide[M_REG] += (d < TOL_REG);
    }

    imprimir("modelo            coincide  acc_test  dif_max   us/ventana\n");
    for (int m = 0; m < M_TOTAL; m++) {
        const int total = (m == M_REG) ? VP_REG_N : VP_N;
        const int clasif = !(m == M_FEAT || m == M_GAF || m == M_REG);
        char acc[12] = "  -  ";
        if (clasif) snprintf(acc, sizeof(acc), "%5.3f", (double)aciertos[m] / total);
        if (m != M_FEAT && m != M_GAF) errores += total - coincide[m];
        snprintf(linea, sizeof(linea), "%-17s %3d/%-3d   %s   %.2e  %8lu\n", NOMBRES[m],
                 coincide[m], total, acc, (double)dif_max[m],
                 (unsigned long)(t_us[m] / total));
        imprimir(linea);
    }
    if (dif_max[M_FEAT] > 1e-3f) {
        imprimir("[AVISO] las caracteristicas difieren de Python mas de lo esperado\n");
        errores++;
    }
    snprintf(linea, sizeof(linea), "%s (%d discrepancias)\n\n",
             errores == 0 ? "RESULTADO: OK, el C reproduce a Python" : "RESULTADO: HAY DIFERENCIAS",
             errores);
    imprimir(linea);
    return errores;
}
