#pragma once
#include "../frame.hpp"
namespace gesture { namespace permission {
enum class Result:uint8_t { none,armed,review,stop };
struct Session {
    bool armed=false,seen=false;
    uint32_t seq=0,t=0;
    void disconnect(){armed=seen=false;}
    // The receiver only allows one review per confirmed open. It never sends HID input.
    Result receive(const uint8_t* b,unsigned n,uint32_t now){
        if(!b || n!=98 || b[0]!=2)return Result::none;
        auto i=get(b+1,4), stamp=get(b+5,4);
        if(seen && (i-seq>=0x80000000u || !uint32_t(i-seq) ||
            stamp-t>=0x80000000u || !uint32_t(stamp-t)))return Result::none;
        seen=true;seq=i;t=stamp;
        if(b[84]==3 || b[86]>=166){armed=false;return Result::stop;}
        if(b[84]==4)return Result::none;
        if(b[84]==1){armed=now-stamp<120 && b[85]>=178;return armed?Result::armed:Result::none;}
        if(!armed || b[84]!=2)return Result::none;
        armed=false;
        if(now-stamp>40)return Result::stop;
        Point pts[14];
        for(unsigned j=0;j<14;++j){
            auto x=b+9+j*5;
            pts[j]={uint16_t(get(x,2)),uint16_t(get(x+2,2)),x[4]};
        }
        auto center=palm(pts);
        if(!center.quality || center.x!=get(b+79,2) || center.y!=get(b+81,2) ||
           center.quality!=b[83])return Result::stop;
        return Result::review;
    }
};
// Audit on one timeline. A host acknowledgement before the motion finishes is valid.
inline bool onTime(int64_t secondUs,int64_t endUs,int64_t ackUs){
    return ackUs>=secondUs && ackUs-secondUs<=40000 && ackUs-endUs<=40000;
}
}}
