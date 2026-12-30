#include "../esp32/xiao/landmarks.hpp"
#include "../esp32/stackchan/analyzer.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
using namespace gesture;
int main(){
    Point input[21]{};
    for(int i=0;i<21;++i) input[i]={uint16_t(i),0,255};
    auto f=from21(input,1,0);
    assert(f.points[1].x==2 && f.points[8].x==10 && f.points[13].x==20 && f.points[14].x==9);
    input[5]={};
    assert(!from21(input,1,0).points[14].quality);
    Analyzer a({7,false,true});
    auto send=[&](unsigned t,int x,unsigned age=5,unsigned peer=7){
        Point p[14];
        for(auto& pt:p) pt={uint16_t(x),8000,255};
        auto packet=encode(from14(p,t,t));
        return a.receive(peer,packet.data,sizeof packet,t+age);
    };
    for(unsigned t=0;t<200;t+=33) assert(send(t,25000)==Action::none);
    assert(send(231,41000,5,8)==Action::none);
    assert(send(231,41000,100)==Action::none);
    assert(send(231,41000,99)==Action::right);
    assert(send(231,41000)==Action::none);
    assert(send(264,41000)==Action::none);
    for(unsigned t=297;t<510;t+=33) assert(send(t,25000)==Action::none);
    assert(send(528,5000)==Action::none);
#ifndef __XTENSA__
    auto file=std::fopen("build/points.txt","r");
    assert(file);
    int count=0,x,y,q;
    while(std::fscanf(file,"%d%d%d",&x,&y,&q)==3){
        Point p[14];
        for(int i=0;i<14;i++){
            p[i]={uint16_t(x),uint16_t(y),uint8_t(q)};
            assert(std::fscanf(file,"%d%d%d",&x,&y,&q)==3);
        }
        auto c=from14(p,0,0).points[14];
        assert(c.quality==q && std::abs(int(c.x)-x)<=1 && std::abs(int(c.y)-y)<=1);
        ++count;
    }
    std::fclose(file);
    std::printf("passed, local frames checked: %d\n",count);
#endif
}
