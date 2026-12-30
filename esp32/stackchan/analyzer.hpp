#pragma once
#include "../frame.hpp"
namespace gesture {
enum class Action { none, left, right };
struct Policy { uint64_t peer; bool allow_left, allow_right; };
// One instance per authenticated stream. Recreate on reconnect.
// now and captured_ms must use the same time base, including sync uncertainty.
class Analyzer {
    Policy policy;
    bool seen=false, tracking=false, latched=false;
    uint32_t last_seq{},last_time{},start{};
    Point origin{};
public:
    explicit Analyzer(Policy p):policy(p){}
    Action receive(uint64_t authenticated_peer,const uint8_t* b,unsigned size,uint32_t now) {
        if(!policy.peer || authenticated_peer!=policy.peer || !b || size!=packet_size || b[0]!=1)
            return Action::none;
        auto seq=get(b+1,4), t=get(b+5,4);
        if(now-t>=100 || (seen && (seq==last_seq || seq-last_seq>=0x80000000u ||
                                  t-last_time>=0x80000000u))) return Action::none;
        if(seen && t-last_time>=100) tracking=latched=false;
        seen=true;
        last_seq=seq;
        last_time=t;
        Point points[14];
        b+=9;
        for(auto& p:points) {
            p={uint16_t(get(b,2)),uint16_t(get(b+2,2)),b[4]};
            b+=5;
        }
        auto p=palm(points);
        if(p.quality<128 || p.x!=get(b,2) || p.y!=get(b+2,2) || p.quality!=b[4]) {
            tracking=latched=false;
            return Action::none;
        }
        // Prototype: horizontal displacement over 0.2 to 3 seconds.
        if(!tracking || t-start>3000) {
            tracking=true;
            latched=false;
            start=t;
            origin=p;
            return Action::none;
        }
        int dx=int(p.x)-origin.x, dy=int(p.y)-origin.y;
        if(latched) {
            if(dx>-4000 && dx<4000) { latched=false; start=t; origin=p; }
            return Action::none;
        }
        if(t-start<200 || dy>6500 || dy< -6500 || (dx<13107 && dx> -13107))
            return Action::none;
        latched=true;
        if(dx>0) return policy.allow_right ? Action::right : Action::none;
        return policy.allow_left ? Action::left : Action::none;
    }
};
}
