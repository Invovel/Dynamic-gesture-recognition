#pragma once
#include "esp_heap_caps.h"
#include <cstdio>
#include <cstdint>

// Snapshot from the application task, outside the timed camera / command path.
// DMA and internal capabilities overlap. Do not add their values together.
inline void v8_memory(const char *board, const char *phase) {
    const auto sample = [board,phase](const char *kind, uint32_t caps) {
        std::printf("v8_ram,%s,%s,%s,free=%zu,largest=%zu,low=%zu\n",
                    board, phase, kind, heap_caps_get_free_size(caps),
                    heap_caps_get_largest_free_block(caps),
                    heap_caps_get_minimum_free_size(caps));
    };
    sample("psram", MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    sample("internal", MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    sample("dma", MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
}
