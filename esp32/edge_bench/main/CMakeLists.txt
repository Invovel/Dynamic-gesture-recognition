idf_component_register(SRCS "main.cpp" INCLUDE_DIRS "../.." "../../../Database/edge_v1/include" PRIV_REQUIRES esp_timer)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3)
