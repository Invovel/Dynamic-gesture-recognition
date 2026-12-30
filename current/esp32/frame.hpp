#pragma once
#include <cstdint>
namespace gesture {
// Normalized image coordinates 0..65535. quality 0 marks missing data.
struct Point { uint16_t x{}, y{}; uint8_t quality{}; };
struct Frame {
    uint32_t sequence{}, captured_ms{};
    Point points[15]{};
};
constexpr int parents[] = {0,4,7,10,12};
inline Point palm(const Point* points) {
    unsigned x=0, y=0;
    uint8_t q=255;
    for (int i : parents) {
        auto p=points[i];
        if (!p.quality) return {};
        x+=p.x;
        y+=p.y;
        if (p.quality<q) q=p.quality;
    }
    return {uint16_t((x+2)/5), uint16_t((y+2)/5), q};
}
// Wire v1. Little-endian, no compiler padding. Only send over an authenticated link.
constexpr int packet_size=84;
struct Packet { uint8_t data[packet_size]{}; };
inline void put(uint8_t* b, uint32_t n, int count) {
    for(int i=0;i<count;++i) b[i]=uint8_t(n>>(8*i));
}
inline uint32_t get(const uint8_t* b,int count) {
    uint32_t n=0;
    for(int i=0;i<count;++i) n|=uint32_t(b[i])<<(8*i);
    return n;
}
}
