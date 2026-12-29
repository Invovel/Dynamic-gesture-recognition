#pragma once
#include "../frame.hpp"
#include "review_weights.hpp"
#include <cmath>
#include <initializer_list>
namespace gesture { namespace review {
enum class Hint : uint8_t { unknown,extend,pair_right,pair_left,close,palm_up };
struct Features { int8_t q[6]; };
inline int absval(int x){return x<0?-x:x;}
inline int8_t quant(float x){int v=int(std::floor(x*32+.5f));return int8_t(v>127?127:v< -127?-127:v);}
inline Hint propose(const Features& v){
    int dx=v.q[0],dy=v.q[1],x=v.q[2],y=v.q[3],e=v.q[4];
    bool horizontal=absval(x)>10 && absval(x)>absval(y) && 5*absval(x)>3*absval(dx);
    int scores[6]={0,e>8?e:0,horizontal && x>0?x:0,horizontal && x<0?-x:0,e< -8?-e:0,
        -dy>10 && -dy>absval(dx) && -5*dy>3*absval(y)?-dy:0};
    int best=0;
    for(int i=1;i<=5;i++)if(scores[i]>scores[best])best=i;
    return Hint(best);
}
inline Hint lookup(const Features& v){
    using review_weights::entries;
    int best[6]={99999,99999,99999,99999,99999,99999};
    for(unsigned i=0;i<sizeof(entries);i+=7){
        int c=entries[i],s=0;
        for(int j=0;j<6;j++)s+=absval(int(v.q[j])-entries[i+1+j])*(j==5?4:5);
        if(s<best[c])best[c]=s;
    }
    int cls=0;
    for(int j=1;j<=5;j++)if(best[j]<best[cls])cls=j;
    if(!cls || best[cls]>259)return Hint::unknown;
    for(int j=0;j<=5;j++)if(j!=cls && best[cls]*10>=9*best[j])return Hint::unknown;
    int dx=v.q[0],dy=v.q[1],x=v.q[2],y=v.q[3],e=v.q[4];
    bool ok=cls==1?e>8:cls==4?e< -8:cls==5?(-dy>10 && -dy>absval(dx) && -dy*5>3*absval(y)):
        ((cls==2?x:-x)>10 && absval(x)>absval(y) && absval(x)*5>3*absval(dx));
    return ok?Hint(cls):Hint::unknown;
}
struct XY{float x,y;};
inline float len(XY a,XY b){float x=a.x-b.x,y=a.y-b.y;return std::sqrt(x*x+y*y);}
struct Sample{float cx,cy,x,y,e,outer,scale;};
inline bool extract(const Frame& f,Sample& s){
    XY p[14]{};
    for(int i:{0,3,4,6,7,9,10,11,12,13}){
        if(!f.points[i].quality)return false;
        p[i]={f.points[i].x*(800.f/65535),f.points[i].y*(450.f/65535)};
    }
    float a=len(p[0],p[7]),b=len(p[4],p[12]),scale=a>b?a:b;
    if(scale<18)return false;
    float cx=0,cy=0;
    for(int i:parents){cx+=p[i].x*.2f;cy+=p[i].y*.2f;}
    s={cx,cy,((p[6].x+p[9].x)*.5f-cx)/scale,((p[6].y+p[9].y)*.5f-cy)/scale,
       (len(p[6],p[4])+len(p[9],p[7]))/(2*scale),(len(p[11],p[10])+len(p[13],p[12]))/(2*scale),scale};
    return true;
}
// Pre-segmented, already authenticated and decoded frames. Never dispatch an action.
inline Hint check(const Frame* frames,unsigned n,bool singleLeft,bool pendingReturn){
    if(!frames || !singleLeft || pendingReturn || n<3 || n>96)return Hint::unknown;
    Sample first{},last{};
    float scales[96];unsigned m=0;uint32_t lastTime=0;
    for(unsigned i=0;i<n;i++){
        if(i && (frames[i].captured_ms-frames[i-1].captured_ms>305 ||
             frames[i].captured_ms==frames[i-1].captured_ms ||
             !uint32_t(frames[i].sequence-frames[i-1].sequence) ||
             frames[i].sequence-frames[i-1].sequence>=0x80000000u))return Hint::unknown;
        Sample cur{};
        if(!extract(frames[i],cur)) continue;
        if(m==0){first=cur;if(frames[i].captured_ms-frames[0].captured_ms>155)return Hint::unknown;}
        else if(frames[i].captured_ms-lastTime>305)return Hint::unknown;
        last=cur;lastTime=frames[i].captured_ms;
        unsigned k=m++;
        while(k && scales[k-1]>cur.scale){scales[k]=scales[k-1];--k;}
        scales[k]=cur.scale;
    }
    if(m<3 || m*5<n*3 || frames[n-1].captured_ms-lastTime>155)return Hint::unknown;
    float scale=(scales[m/2]+scales[(m-1)/2])*.5f;
    Features q{{quant((last.cx-first.cx)/scale),quant((last.cy-first.cy)/scale),
        quant(last.x-first.x),quant(last.y-first.y),quant(last.e-first.e),quant(last.outer-first.outer)}};
    auto hint=lookup(q);
    return hint==propose(q)?hint:Hint::unknown;
}
}}
