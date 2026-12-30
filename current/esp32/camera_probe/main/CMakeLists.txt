idf_component_register(SRCS "main.cpp" INCLUDE_DIRS "../.." "../../../Database/edge_v1/include" "../../../Database/edge_v4" PRIV_REQUIRES esp_timer esp32-camera espressif__esp_jpeg)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3)
