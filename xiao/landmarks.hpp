#pragma once
#include "../frame.hpp"
namespace gesture {
inline Frame from14(const Point (&input)[14],uint32_t seq,uint32_t capture) {
    Frame f{seq,capture};
    for(int i=0;i<14;++i) f.points[i]=input[i].quality ? input[i] : Point{};
    f.points[14]=palm(f.points);
    return f;
}
// PC teacher adapter. Input must already be in full-frame coordinates.
inline Frame from21(const Point (&input)[21],uint32_t seq,uint32_t capture) {
    constexpr int map[]={0,2,3,4,5,6,8,9,10,12,13,16,17,20};
    Point selected[14];
    for(int i=0;i<14;++i) selected[i]=input[map[i]];
    return from14(selected,seq,capture);
}
inline Packet encode(const Frame& f) {
    Packet packet{};
    auto b=packet.data;
    b[0]=1;
    put(b+1,f.sequence,4);
    put(b+5,f.captured_ms,4);
    b+=9;
    for(auto p:f.points) {
        put(b,p.x,2);
        put(b+2,p.y,2);
        b[4]=p.quality;
        b+=5;
    }
    return packet;
}
}
