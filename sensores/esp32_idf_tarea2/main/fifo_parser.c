#include "fifo_parser.h"
fifo_result_t fifo_parse(const uint8_t *data, size_t size, fifo_acc_fn acc, void *arg) {
    fifo_result_t r = {0};
    size_t p = 0;
    while (p < size) {
        uint8_t h = data[p] & 0xFC;
        size_t n;
        if (h == 0x80) break; /* FIFO vacio / overread */
        if (h == 0x84) n = 7;
        else if (h == 0x40) n = 2;
        else if (h == 0x44) n = 4;
        else if (h == 0x48) n = 5;
        else { r.malformed++; break; }
        if (size - p < n) break;
        if (h == 0x84) acc(arg, data + p + 1);
        if (h == 0x40) {
            /* callback NULL avisa el salto ANTES de la siguiente muestra. */
            r.skipped += data[p + 1];
            if (data[p + 1] == 255) r.saturated_skips++;
            for (unsigned i = 0; i < data[p + 1]; ++i) acc(arg, NULL);
        }
        p += n;
    }
    r.consumed = p;
    return r;
}
