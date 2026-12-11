idf_component_register(SRCS "main.c" "tcp_cliente.c" "fifo_parser.c" "ml_inferencia.c" "ml_autoprueba.c"
                       INCLUDE_DIRS "."
                       PRIV_REQUIRES esp_driver_i2c esp_wifi esp_netif esp_event nvs_flash esp_timer)
