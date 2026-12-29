#pragma once
#include "palm_permission.hpp"
#include <cmath>
namespace gesture { namespace v7 {
struct Bank {
    bool valid[11]{};
    float centers[11][16]{};
};
struct Review {
    permission::Session session;
    float origin[16]{};
    static float distance(const float* a,const float* b){
        float sum=0;
        for(int j=0;j<16;++j){float d=a[j]-b[j];sum+=d*d;}
        return std::sqrt(sum);
    }
    static bool features(const uint8_t* b,float* x){
        float pts[14][2];
        for(unsigned j=0;j<14;++j){
            const uint8_t* p=b+9+5*j;
            if(!p[4])return false;
            pts[j][0]=get(p,2)*(800.f/65535);
            pts[j][1]=get(p+2,2)*(450.f/65535);
        }
        auto length=[&](int a,int c){
            float dx=pts[a][0]-pts[c][0],dy=pts[a][1]-pts[c][1];
            return std::sqrt(dx*dx+dy*dy);
        };
        float scale=std::fmax(24.f,std::fmax(length(0,7),length(4,12)));
        const int ids[]={3,4,6,7,9,11,12,13};
        for(int id:ids)for(int j=0;j<2;++j)*x++=(pts[id][j]-pts[0][j])/scale;
        return true;
    }
    // Returns a visible candidate only. -1 means no new candidate, never an OS action.
    int push(const uint8_t* b,unsigned n,uint32_t now,const Bank& bank){
        auto status=session.receive(b,n,now);
        using R=permission::Result;
        if(status==R::armed){
            if(!features(b,origin))session.armed=false;
            return -1;
        }
        if(status!=R::review)return -1;
        float x[16];
        if(!features(b,x) || distance(x,origin)<.5f)return -1;
        int best=0;
        float nearest=1.e6f;
        for(int j=0;j<11;++j){
            if(b[87+j]>b[87+best])best=j;
            if(bank.valid[j])nearest=std::fmin(nearest,distance(x,bank.centers[j]));
        }
        if(best<2 || best==7 || best==10 || !bank.valid[best] || b[87+best]<115)return -1;
        float cost=distance(x,bank.centers[best]);
        return cost>2.f || cost>nearest+1.f ? -1 : best;
    }
};
}}
