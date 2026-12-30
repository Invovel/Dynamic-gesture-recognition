#pragma once
#include <algorithm>
#include <cstdint>
#include <cmath>

// Empty-scene statistics exist only in RAM during a guided run. Remove global
// brightness drift. Only propose a crop if the full-image model abstains.
// Never change the network input, skip local verification or mask a fixed area.
namespace background {
constexpr int W=96,H=64,N=W*H,Tile=8,Cols=W/Tile,Blocks=N/(Tile*Tile);
static float mean[N], variance[Blocks];
static unsigned count;
static int state; // 0 off, 1 learning, 2 frozen
inline void clear(){
    std::fill_n(mean,N,0.f);
    std::fill_n(variance,Blocks,0.f);
    count=0;state=0;
}
inline int block(int i){return i%W/Tile+(i/W/Tile)*Cols;}
inline bool locate(const uint8_t* gray,float &cx,float &cy){
    if(!state)return false;
    float shifts[Blocks]{};
    for(int i=0;i<N;i++)shifts[block(i)]+=gray[i]-mean[i];
    std::sort(shifts,shifts+Blocks);
    const float drift=count?(shifts[Blocks/2]+shifts[Blocks/2-1])/(2*Tile*Tile):0;
    if(state==1){
        ++count;
        const float rate=1.f/count;
        for(int i=0;i<N;i++){
            const float v=gray[i]-drift,delta=v-mean[i];
            mean[i]+=rate*delta;
            variance[block(i)]+=delta*(v-mean[i]);
        }
        return false;
    }
    if(count<2)return false;
    float energy[Blocks]{};
    for(int i=0;i<N;i++){
        float d=gray[i]-drift-mean[i];
        energy[block(i)]+=d*d;
    }
    float weight=0,x=0,y=0;
    for(int j=0;j<Blocks;j++){
        // Account for variation measured during the empty scene. The
        // global exposure shift has already been removed above.
        const float noise=variance[j]/(count-1)*(1.f+1.f/count)+Tile*Tile;
        shifts[j]=energy[j]=std::max(0.f,energy[j]-noise);
    }
    std::sort(shifts,shifts+Blocks);
    const float q3=shifts[3*Blocks/4],q1=shifts[Blocks/4];
    const float fence=q3+1.5f*(q3-q1);
    for(int j=0;j<Blocks;j++){
        const float excess=std::max(0.f,energy[j]-fence);
        weight+=excess;
        x+=excess*(j%Cols+.5f);y+=excess*(j/Cols+.5f);
    }
    if(weight<=0)return false;
    cx=x*Tile/(W*weight);cy=y*Tile/(H*weight);
    return true;
}
}
