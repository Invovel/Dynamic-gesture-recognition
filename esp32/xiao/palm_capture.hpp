#pragma once
#include <cstdint>
#include "landmarks.hpp"
namespace gesture { namespace wake {
// Feed only a fresh cheap marker score pair. Cache the latest three source frames.
enum class Request : uint8_t { none, start, verify, cancel };
struct Capture {
    bool active=false, sent=false, seen=false, due=false;
    uint32_t last=0, first=0, previous=0, target=0;
    uint8_t rise=0,low=0;
    void clear(){active=sent=due=false;rise=low=0;}
    Request push(uint32_t seq,uint32_t ms,float open,float fist){
        if(seen && (!uint32_t(seq-previous) || seq-previous>=0x80000000u ||
           !uint32_t(ms-last) || ms-last>=0x80000000u))return Request::none;
        if(seen && (ms-last>=120 || seq-previous!=1))clear();
        seen=true;last=ms;previous=seq;
        if(fist>=.65f){clear();return Request::cancel;}
        rise=open>=.70f ? (rise<3?rise+1:3) : 0;
        low=open<.35f ? (low<4?low+1:4) : 0;
        if(!active && rise==3){
            active=true;first=seq-2;sent=due=false;
            return Request::start;
        }
        if(!active || seq-first<4)return Request::none;
        if(!sent && open<.35f){sent=due=true;target=seq+2;}
        if(low>=4)active=false;
        if(due && seq==target){due=false;return Request::verify;}
        return Request::none;
    }
};
constexpr unsigned bytes=98;
struct Payload { uint8_t data[bytes]{}; };
// kind: 4 buffered, 1 confirmed start, 2 verification, 3 cancellation.
// The application supplies a trusted, ordered transport and shared capture time.
inline Payload package(const Frame& frame,uint8_t kind,uint8_t palmScore,uint8_t fistScore,
                       const uint8_t (&pose)[11]){
    auto original=encode(frame);
    Payload p{};
    for(int i=0;i<packet_size;i++)p.data[i]=original.data[i];
    p.data[0]=2;p.data[84]=kind;p.data[85]=palmScore;p.data[86]=fistScore;
    for(int i=0;i<11;i++)p.data[87+i]=pose[i];
    return p;
}
}}
