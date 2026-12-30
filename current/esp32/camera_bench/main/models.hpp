#pragma once
// Test inference on six consecutive complete 2D poses. No command generation.
#include "bench_weights.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
namespace bench {
using namespace weights;
using std::max;
using std::min;
struct XY {
    float x,y;
    XY operator+(XY b)const{return {x+b.x,y+b.y};}
    XY operator-(XY b)const{return {x-b.x,y-b.y};}
    XY operator*(float b)const{return {x*b,y*b};}
    float norm()const{return sqrtf(x*x+y*y);}
    float cross(XY b)const{return x*b.y-y*b.x;}
    float dot(XY b)const{return x*b.x+y*b.y;}
};
struct Pose {
    XY p[15],track[5];
    float size,face,ext[4],f[8],wrist;
    int fingers;
    void set(const gesture::Frame &frame){
        for(int i=0;i<15;i++) p[i]={frame.points[i].x*(640.f/65535),frame.points[i].y*(360.f/65535)};
        p[14]=(p[0]+p[4]+p[7]+p[10]+p[12])*.2f;
        auto d=[&](int a,int b){return (p[a]-p[b]).norm();};
        size=max(1.f,max(d(0,7),d(4,12)));
        track[0]=p[14];track[1]=p[6];track[2]=(p[6]+p[9])*.5f;
        track[3]=track[2]-p[14];track[4]=(p[11]+p[13])*.5f-p[14];
        float area=(p[4]-p[0]).cross(p[12]-p[0]);
        face=area/(size*size);
        wrist=atan2f(p[7].y-p[0].y,p[7].x-p[0].x);
        int roots[]={4,7,10,12},tips[]={6,9,11,13};
        float e[4];
        for(int i=0;i<4;i++){
            ext[i]=d(roots[i],tips[i]);
            e[i]=ext[i]/max(1.f,d(roots[i],0));
        }
        f[0]=track[3].x/size;f[1]=track[3].y/size;
        f[2]=e[0];f[3]=e[1];f[4]=d(3,4)/max(d(0,4),1.f);
        f[5]=(ext[2]+ext[3])/max(1.f,ext[0]+ext[1]);
        f[6]=-area/max(1.f,fabsf(area));f[7]=d(6,13)/size;
        bool thumb=f[4]>.65f || ((p[2]-p[1]).dot(p[3]-p[2])>0 && (p[3]-p[4]).dot(p[4]-p[12])>0);
        fingers=e[0]>.65f && e[1]>.65f && e[2]<=.68f && e[3]<=.68f ? (thumb?3:2):0;
    }
};
static Pose seq[6];
static int count=0;
inline void reset(){count=0;}
inline uint8_t network(const float *x,const float *w,const float *b,const float *v,const float *a,int n){
    float total[5]={};
    for(int flip=0;flip<4;flip++){
        float h[24];
        for(int j=0;j<24;j++){
            float s=b[j];
            for(int i=0;i<40;i++)
                s+=w[i*24+j]*((i<26 && (flip&(1<<(i%2))))?-x[i]:x[i]);
            h[j]=tanhf(s);
        }
        for(int k=0;k<n;k++){
            float s=a[k];
            for(int j=0;j<24;j++)s+=h[j]*v[j*n+k];
            total[k<4 && (flip&(1<<(k/2))) ? (k^1):k]+=s;
        }
    }
    return std::max_element(total,total+n)-total;
}
inline void direction_vote(uint8_t *out){
    auto &a=seq[0],&b=seq[2],&c=seq[5];
    float sizes[]={a.size,b.size,c.size};
    std::sort(sizes,sizes+3);
    float s=sizes[1],x[40];int k=0;
    XY dp=(c.track[0]-a.track[0])*(1/s),df=c.track[3]*(1/c.size)-a.track[3]*(1/a.size);
    float palm=dp.norm(),finger=df.norm();
    auto add=[&](XY t){x[k++]=t.x;x[k++]=t.y;};
    for(int i=0;i<5;i++)for(auto end:{&b,&c})
        add((end->track[i]-a.track[i])*(1/(s*max(.25f,max(palm,finger)))));
    for(XY v:{palm>=.56f*finger?dp:df,dp,df})add(v*(1/max(v.norm(),.15f)));
    x[k++]=a.face*c.face;
    x[k++]=max({a.face,b.face,c.face})-min({a.face,b.face,c.face});
    x[k++]=fabsf(a.face);x[k++]=fabsf(c.face);
    x[k++]=min(palm*2,1.f);x[k++]=min(finger*2,1.f);
    for(int i=0;i<4;i++)x[k++]=(c.ext[i]-a.ext[i])/s;
    for(float v:c.ext)x[k++]=v/s;
    for(float &v:x)v=max(-5.f,min(v,5.f));
    out[0]=network(x,directionw,directionb,directionv,directiona,5);
    out[1]=network(x,axisw,axisb,axisv,axisa,4);
}
inline uint8_t prefix_vote(){
    float x[41]={};
    int n=0;
    for(int i=0;i<6;i++){
        auto &s=seq[i];
        if(s.fingers)n++;
        if(i)x[27]+=remainderf(s.wrist-seq[i-1].wrist,6.283185307f);
        x[39]=i?min(x[39],s.f[5]):s.f[5];x[40]=max(x[40],s.f[5]);
    }
    int j=0;
    for(int t:{0,2,3}){
        XY prev{};
        for(auto &s:seq){
            XY q=(s.track[t]-seq[0].track[t])*(1/seq[0].size);
            int k=2*j;
            x[k]=q.x;x[k+1]=q.y;
            for(int r=k;r<=k+1;r++){
                x[r+6]=min(x[r+6],x[r]);x[r+12]=max(x[r+12],x[r]);
            }
            x[18+j]+=(q-prev).norm();x[21+j]+=prev.cross(q);prev=q;
        }
        x[24+j]=prev.norm()/max(x[18+j],1e-6f);j++;
    }
    std::copy(seq[5].f,seq[5].f+8,x+28);
    x[36]=n>0;x[37]=n/6.f;x[38]=seq[5].fingers>0;
    int votes[7]={};
    for(int i:roots){
        while(trees[i].var!=255)i=x[trees[i].var]<=trees[i].split?i+1:trees[i].right;
        votes[trees[i].label]++;
    }
    return std::max_element(votes,votes+7)-votes;
}
inline uint8_t turn_vote(){
    int first=0,last=5;
    while(first<6&&!seq[first].fingers)first++;
    while(last>=0&&!seq[last].fingers)last--;
    if(last-first<2)return 255;
    float sizes[6];int n=last-first+1;
    for(int i=0;i<n;i++)sizes[i]=seq[first+i].size;
    std::sort(sizes,sizes+n);
    float s=(sizes[(n-1)/2]+sizes[n/2])*.5f;
    float v[9]={};v[5]=v[6]=1e9f;
    for(int tip:{3,6,9}){
        if(tip==3 && (seq[first].fingers!=3||seq[last].fingers!=3))continue;
        for(int sparse=0;sparse<=1;sparse++){
            if(sparse && tip==3)continue;
            int l=sparse?0:first,r=sparse?5:last;
            XY prev{},sum{};
            float area=0,len=0,xx=0,yy=0,xy=0;
            for(int i=l;i<=r;i++){
                XY q=(seq[i].p[tip]-seq[l].p[tip])*(1/s);
                len+=(q-prev).norm();area+=prev.cross(q);prev=q;
                sum=sum+q;xx+=q.x*q.x;yy+=q.y*q.y;xy+=q.x*q.y;
            }
            float chord=prev.norm(),p=len+chord;
            if(tip!=3){
                v[2*sparse]+=area*.5f;
                v[2*sparse+1]+=3.14159265f*area/max(1e-9f,p*p);
            }
            if(!sparse){
                v[5]=min(v[5],len);v[6]=min(v[6],fabsf(area));
                if(tip==3)continue;
                v[4]+=.5f*len;v[7]+=.5f*chord/max(len,1e-9f);
                xx-=sum.x*sum.x/n;yy-=sum.y*sum.y/n;xy-=sum.x*sum.y/n;
                v[8]+=.5f*sqrtf(max(0.f,(xx+yy-hypotf(xx-yy,2*xy))/(2*n)));
            }
        }
    }
    for(int k:{0,2,6})v[k]=asinhf(v[k]);
    for(int k:{4,5})v[k]=log1pf(v[k]);
    float yes=detect[9],cw=orient[4];
    for(int k=0;k<9;k++){
        float x=v[k]/scale[k];
        yes+=fabsf(x)*detect[k];
        if(k<4)cw+=x*orient[k];
    }
    return yes<=0 || cw==0?0:cw>0?1:2;
}
inline void predict(const gesture::Frame& f,uint8_t *out){
    memset(out,255,4);
    for(auto &p:f.points)if(!p.quality){reset();return;}
    if(count==6){memmove(seq,seq+1,5*sizeof(Pose));count--;}
    seq[count++].set(f);
    if(count<6)return;
    direction_vote(out);out[2]=prefix_vote();out[3]=turn_vote();
}
}
