#pragma once
#include "student.hpp"
#include "roi_weights.hpp"
#include <cmath>
namespace gesture { namespace student {
// Grayscale source is unmirrored. An integer box filter approximates PC area resizing.
// Split hardware uses a 180-degree rotation with NO preview mirror.
// Other (unrotated) callers keep their legacy horizontal mirror.
inline void resize(const uint8_t* gray,int width,int x,int y,int w,int h,uint8_t* dst,int rotated_height=0){
    for(int j=0;j<64;j++)for(int i=0;i<96;i++){
        int sum=0,n=0;
        for(int b=j*h/64;b<(j+1)*h/64;b++)for(int a=i*w/96;a<(i+1)*w/96;a++){
            const int row=rotated_height ? rotated_height-1-y-b : y+b;
            const int col=width-1-x-a;
            sum+=gray[row*width+col]; ++n;
        }
        *dst++=uint8_t((sum+n/2)/n);
    }
}
inline void refine(Workspace& t,const uint8_t* gray,float (&p)[29]){
    using namespace roi_weights;
    contrast(gray,t.b);
    conv(t.b,t.a,64,96,1,8,w0,b0,s0);
    conv(t.a,t.b,32,48,8,16,w1,b1,s1);
    conv(t.b,t.a,16,24,16,24,w2,b2,s2);
    conv(t.a,t.b,8,12,24,32,w3,b3,s3);
    for(int i=0;i<64;i++)t.a[i]=relu(dot(t.b,768,w4+i*768,b4[i],s4[i]));
    for(int i=0;i<29;i++)p[i]=dot(t.a,64,w5+i*64,b5[i],s5[i]);
}
inline int origin(const float* p,int axis,float span,int dim,int extent){
    float lo=p[axis],hi=lo;
    for(int i=axis+2;i<28;i+=2){lo=fminf(lo,p[i]);hi=fmaxf(hi,p[i]);}
    int a=int(roundf(((hi+lo)*.125f+.5f-span*.5f)*dim));
    return a<0?0:a>dim-extent?dim-extent:a;
}
struct RoiTrace {
    float coarse{},local{};
    uint16_t x{},y{},w{},h{};
    uint8_t *overview{};
};
using LocateFallback=bool (*)(const uint8_t*,float&,float&);
inline Frame annotate_roi(Workspace& t,uint8_t (&buf)[6144],const uint8_t* img,int w,int h,uint32_t seq,uint32_t time,RoiTrace* trace=nullptr,bool rotate180=false,LocateFallback fallback=nullptr){
    Point points[14]{};float p[29];
    if(!img || w<200 || h<108)return from14(points,seq,time);
    resize(img,w,0,0,w,h,buf,rotate180?h:0);infer(t,buf,p);
    if(trace){
        trace->coarse=p[28];
        trace->w=trace->h=0;
        trace->local=0;
        if(trace->overview)for(int i=0;i<6144;i++)trace->overview[i]=buf[i];
    }
    float cx=0,cy=0;
    bool alternate=fallback && fallback(buf,cx,cy);
    if(p[28]<0&&!alternate)return from14(points,seq,time);
    int a=int(roundf(.48f*w)),b=int(roundf(.60f*h));
    int u=origin(p,0,.48f,w,a),v=origin(p,1,.60f,h,b);
    if(p[28]<0){
        u=int(roundf(fminf(w-a,fmaxf(0.f,cx*w-.5f*a))));
        v=int(roundf(fminf(h-b,fmaxf(0.f,cy*h-.5f*b))));
    }
    resize(img,w,u,v,a,b,buf,rotate180?h:0);refine(t,buf,p);
    if(trace){
        trace->x=u;trace->y=v;trace->w=a;trace->h=b;
        trace->local=p[28];
    }
    if(p[28]>=0)for(int i=0;i<14;i++){
        float x=(u+(.5f+.25f*p[2*i])*a)/w,y=(v+(.5f+.25f*p[2*i+1])*b)/h;
        if(x>=0 && x<=1 && y>=0 && y<=1)
            points[i]={uint16_t(x*65535+.5f),uint16_t(y*65535+.5f),1};
    }
    return from14(points,seq,time);
}
}}
