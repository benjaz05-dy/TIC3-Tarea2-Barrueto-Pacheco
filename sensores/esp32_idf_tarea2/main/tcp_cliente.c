#include "tcp_cliente.h"

#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <unistd.h>
#include <errno.h>
#include <sys/time.h>
#include "freertos/task.h"

#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"

#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_log.h"
#include "nvs_flash.h"

#define WIFI_SSID "iPhone de Eustas"
#define WIFI_PASS "Pachec1652"

// IP DE LA RASPBERRY PI
#define SERVER_IP "172.20.10.10"
#define SERVER_PORT 5000

#define WIFI_OK_BIT BIT0

static const char *TAG_TCP = "TCP_BMI270";
static EventGroupHandle_t wifi_eventos;
static int socket_tcp = -1;

static void evento_wifi(
    void *arg,
    esp_event_base_t base,
    int32_t id,
    void *data
) {
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(wifi_eventos, WIFI_OK_BIT);
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        xEventGroupSetBits(wifi_eventos, WIFI_OK_BIT);
        ESP_LOGI(TAG_TCP, "WiFi conectado, IP obtenida");
    }
}

void wifi_iniciar(void) {
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);

    wifi_eventos = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(esp_event_handler_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &evento_wifi, NULL
    ));
    ESP_ERROR_CHECK(esp_event_handler_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &evento_wifi, NULL
    ));

    wifi_config_t wifi_config = {0};
    snprintf((char *)wifi_config.sta.ssid, sizeof(wifi_config.sta.ssid), "%s", WIFI_SSID);
    snprintf((char *)wifi_config.sta.password, sizeof(wifi_config.sta.password), "%s", WIFI_PASS);

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());

    // Desactivar ahorro de energia WiFi para minimizar latencia a 1600 Hz
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

    ESP_LOGI(TAG_TCP, "Conectando al WiFi...");
    xEventGroupWaitBits(wifi_eventos, WIFI_OK_BIT, pdFALSE, pdTRUE, portMAX_DELAY);
    ESP_LOGI(TAG_TCP, "WiFi listo");
}

static char control[96];
static size_t control_len;
static bool control_largo;
static uint32_t numero_frame;

void tcp_desconectar(void) {
    if (socket_tcp >= 0) { shutdown(socket_tcp, SHUT_RDWR); close(socket_tcp); socket_tcp = -1; }
    control_len = 0; control_largo = false;
}

bool tcp_conectar(void) {
    tcp_desconectar();
    EventBits_t bits = xEventGroupWaitBits(wifi_eventos, WIFI_OK_BIT, pdFALSE, pdTRUE, pdMS_TO_TICKS(5000));
    if (!(bits & WIFI_OK_BIT)) return false;
    socket_tcp = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    if (socket_tcp < 0) return false;
    int uno = 1;
    struct timeval timeout = {.tv_sec = 2};
    setsockopt(socket_tcp, IPPROTO_TCP, TCP_NODELAY, &uno, sizeof(uno));
    setsockopt(socket_tcp, SOL_SOCKET, SO_KEEPALIVE, &uno, sizeof(uno));
    setsockopt(socket_tcp, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
    struct sockaddr_in destino = {.sin_family = AF_INET, .sin_port = htons(SERVER_PORT)};
    if (inet_pton(AF_INET, SERVER_IP, &destino.sin_addr) != 1 ||
        connect(socket_tcp, (struct sockaddr *)&destino, sizeof(destino)) != 0) {
        ESP_LOGW(TAG_TCP, "No conecta a %s:%d errno=%d", SERVER_IP, SERVER_PORT, errno);
        tcp_desconectar(); return false;
    }
    numero_frame = 0;
    ESP_LOGI(TAG_TCP, "TCP binario FIFO conectado a %s:%d", SERVER_IP, SERVER_PORT);
    return true;
}

int tcp_comando(char *linea, size_t capacidad, bool bloquear) {
    if (socket_tcp < 0) return -1;
    while (true) {
        char c;
        int n = recv(socket_tcp, &c, 1, bloquear ? 0 : MSG_DONTWAIT);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return 0;
        if (n <= 0) { tcp_desconectar(); return -1; }
        if (c == '\r') continue;
        if (c == '\n') {
            control[control_len] = 0;
            bool largo = control_largo || control_len >= capacidad;
            if (!largo) memcpy(linea, control, control_len + 1);
            control_len = 0; control_largo = false;
            return largo ? -2 : 1;
        }
        if (control_len < sizeof(control) - 1) control[control_len++] = c;
        else control_largo = true;
    }
}

typedef struct __attribute__((packed)) {
    char magic[4]; uint8_t version, tipo; uint16_t bytes;
    uint32_t sesion, numero;
} cabecera_t;
_Static_assert(sizeof(cabecera_t) == 16, "Cabecera incorrecta");

bool tcp_frame(uint8_t tipo, uint32_t sesion, const void *datos, uint16_t cantidad) {
    if (socket_tcp < 0 || cantidad > 1536) return false;
    uint8_t paquete[16 + 1536];
    cabecera_t h = {.magic = {'I','M','U','2'}, .version = 1, .tipo = tipo,
                   .bytes = cantidad, .sesion = sesion, .numero = numero_frame++};
    memcpy(paquete, &h, 16); memcpy(paquete + 16, datos, cantidad);
    size_t enviados = 0;
    while (enviados < 16U + cantidad) {
        int n = send(socket_tcp, paquete + enviados, 16U + cantidad - enviados, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            ESP_LOGW(TAG_TCP, "TX fallo errno=%d; sesion incompleta", errno);
            tcp_desconectar(); return false;
        }
        enviados += n;
    }
    return true;
}
