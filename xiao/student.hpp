#pragma once
#include "landmarks.hpp"
#include "student_weights.hpp"
// Reference INT8 inference. Input is a 96x64 mirrored, resized grayscale image.
// Allocate one Workspace in static storage per worker, never on the task stack.
namespace gesture { namespace student {
struct Workspace { int8_t a[12288],b[6144]; };
inline int8_t relu(float f) {return f<=0?0:f>=127?127:int8_t(f+.5f);}
inline void contrast(const uint8_t *img,int8_t *out) {
    for(int y=0;y<64;y++)for(int x=0;x<96;x++){
        int sum=0,n=0;
        for(int j=y-3;j<=y+3;j++)if(j>=0 && j<64)
            for(int i=x-3;i<=x+3;i++)if(i>=0 && i<96){sum+=img[j*96+i];++n;}
        const int z=2*(int(img[y*96+x])-(sum+n/2)/n);
        out[y*96+x]=int8_t(z< -128?-128:z>127?127:z);
    }
}
inline void conv(const int8_t *in,int8_t *out,int h,int w,int ci,int co,
                 const int8_t* weight,const int32_t* bias,const float* scale) {
    for(int k=0;k<co;k++)for(int y=0;y<h;y+=2)for(int x=0;x<w;x+=2){
        int32_t v=bias[k];
        for(int c=0;c<ci;c++)for(int j=0;j<3;j++){
            int yy=y+j-1;
            if(yy<0 || yy>=h) continue;
            auto p=in+(c*h+yy)*w;
            auto q=weight+((k*ci+c)*3+j)*3;
            if(x) v+=p[x-1]*q[0];
            v+=p[x]*q[1]+p[x+1]*q[2];
        }
        *out++=relu(v*scale[k]);
    }
}
inline float dot(const int8_t* in,int n,const int8_t* w,int32_t bias,float scale){
    for(int i=0;i<n;i++)bias+=in[i]*w[i];
    return bias*scale;
}
inline void infer(Workspace& t,const uint8_t* gray,float (&p)[29]){
    using namespace student_weights;
    contrast(gray,t.b);
    conv(t.b,t.a,64,96,1,8,w0,b0,s0);
    conv(t.a,t.b,32,48,8,16,w1,b1,s1);
    conv(t.b,t.a,16,24,16,24,w2,b2,s2);
    conv(t.a,t.b,8,12,24,32,w3,b3,s3);
    for(int i=0;i<64;i++)t.a[i]=relu(dot(t.b,768,w4+i*768,b4[i],s4[i]));
    for(int i=0;i<29;i++)p[i]=dot(t.a,64,w5+i*64,b5[i],s5[i]);
}
// Presence is a whole-image estimate, not independent point confidence.
// Quality 1 marks experimental points and prevents legacy command submission.
inline Frame annotate(Workspace& t,const uint8_t* gray,uint32_t seq,uint32_t captured_ms){
    float raw[29];infer(t,gray,raw);
    Point points[14]{};
    if(raw[28]>=0)for(int i=0;i<14;i++){
        float x=.5f+raw[2*i]*.25f,y=.5f+raw[2*i+1]*.25f;
        if(x>=0 && x<=1 && y>=0 && y<=1)
            points[i]={uint16_t(x*65535+.5f),uint16_t(y*65535+.5f),1};
    }
    return from14(points,seq,captured_ms);
}
}}
