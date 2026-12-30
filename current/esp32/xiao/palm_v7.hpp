#pragma once
#include "palm_capture.hpp"
#include <cmath>
namespace gesture { namespace v7 {
// Caller keeps a 3-frame ring. Only start and verify require the 14-point head.
// stop and cancel both use type 3 on the wire. No camera or HID access here.
enum class Request { none, start, verify, stop, cancel };
inline float movement(const uint8_t* prev,const uint8_t* cur){
    if(!prev)return 0;
    unsigned sum=0;
    for(unsigned i=0;i<44*36;++i){
        int d=std::abs(int(cur[i])-int(prev[i]));
        if(d>5)sum+=d-5;
    }
    return float(sum)/(44*36);
}
inline void refine(float (&p)[11],const float (&aux)[11]){
    float mass=p[5]+p[6], alt=aux[5]+aux[6];
    if(mass>=.5f && alt>=.5f){
        p[5]=mass*aux[5]/alt;
        p[6]=mass*aux[6]/alt;
    }
}
struct Capture {
    struct State {
        unsigned rise=0,low=0,fists=0,still=0;
        uint32_t first=0, start=0;
        bool released=false,armed=false,locked=false,slow=false;
        float peak=0,energy=0;
    } s;
    bool seen=false;
    uint32_t seq=0,t=0;
    Request push(uint32_t i,uint32_t ms,float op,float cl,float d,bool present=true){
        if(seen && (!uint32_t(i-seq) || i-seq>=0x80000000u ||
           !uint32_t(ms-t) || ms-t>=0x80000000u))return Request::none;
        bool gap=seen && (i-seq!=1 || ms-t>=120);
        seen=true;seq=i;t=ms;
        if(!present || gap){s={};return Request::stop;}
        s.fists=cl>=.45f?s.fists+1:0;
        s.still=d<.5f?s.still+1:0;
        if(cl>=.85f || (cl>=.8f && d<.5f) || (s.fists>=2 && s.still>=2)){
            bool fresh=!s.locked;
            s={};s.locked=true;
            return fresh?Request::cancel:Request::none;
        }
        s.rise=op>=.70f?s.rise+1:0;
        if(s.rise==3 && (!s.armed || s.released)){
            s.first=i-2;s.armed=true;s.locked=s.released=false;
            s.peak=0;s.low=0;
            return Request::start;
        }
        if(!s.armed || i-s.first<4)return Request::none;
        if(op>=(s.low<4?.35f:.5f)){
            s.low=0;s.peak=0;
            return Request::none;
        }
        if(!s.low){s.start=ms;s.energy=0;}
        ++s.low;s.energy+=d;
        if(s.low>=4)s.released=true;
        if(d>s.peak)s.peak=d;
        if(s.low==6)s.slow=s.energy<4.5f;
        auto age=ms-s.start;
        if(age>=380 || (s.low>=10 && age>=240 && (!s.slow || op>=.35f))){
            s.armed=false;
            return s.peak>=.5f && op<.35f?Request::verify:Request::stop;
        }
        return Request::none;
    }
};
}}
