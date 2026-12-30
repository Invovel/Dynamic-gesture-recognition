#include "../esp32/xiao/palm_capture.hpp"
#include "../esp32/stackchan/palm_permission.hpp"
#include <cassert>
#include <cstdio>
using namespace gesture;
int main(){
    wake::Capture capture;
    using R=wake::Request;
    assert(capture.push(0,0,1,0)==R::none);
    assert(capture.push(1,33,1,0)==R::none);
    assert(capture.push(2,66,1,0)==R::start);
    for(unsigned i=3;i<=12;i++)assert(capture.push(i,i*33,1,0)==R::none);
    for(unsigned i=13;i<15;i++)assert(capture.push(i,i*33,0,0)==R::none);
    assert(capture.push(15,495,0,0)==R::verify);
    assert(capture.push(16,530,0,1)==R::cancel);
    permission::Session s;
    Point p[14];for(auto& a:p)a=Point{25000,27000,255};
    uint8_t scores[11]{};
    auto send=[&](unsigned i,unsigned type,unsigned age=0){
        auto b=wake::package(from14(p,i,i*33),type,255,0,scores);
        return s.receive(b.data,sizeof b,i*33+age);
    };
    using V=permission::Result;
    assert(send(1,2)==V::none);
    assert(send(2,1)==V::armed);
    assert(send(10,2)==V::review);
    assert(send(11,2)==V::none);
    assert(send(12,1)==V::armed);
    assert(send(13,3)==V::stop);
    assert(send(14,2)==V::none);
    assert(send(15,1)==V::armed);
    assert(send(18,2,41)==V::stop);
    assert(permission::onTime(100000,110000,140000));
    assert(!permission::onTime(100000,110000,140001));
    assert(!permission::onTime(100000,90000,130001));
    puts("capture and receiver checks passed");
}
