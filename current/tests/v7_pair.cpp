#include "../esp32/xiao/palm_v7.hpp"
#include "../esp32/stackchan/palm_v7.hpp"
#include <cassert>
#include <iostream>
#include <fstream>
using namespace gesture::v7;
int main(){
    std::ifstream in("build/v7_trace.txt");
    assert(in);
    int count=0, hits=0, wakes=0, cancels=0;
    for(int k=18;k<=21;++k){
        int n;
        in>>n;
        Bank bank;
        for(int j=0;j<11;++j){
            in>>bank.valid[j];
            for(auto& value:bank.centers[j])in>>value;
        }
        Capture xiao;
        Review body;
        for(int r=0;r<n;++r){
            unsigned i,ms,kind;
            float op,cl,d;
            int answer;
            in>>i>>ms>>op>>cl>>d>>kind>>answer;
            assert(in && r==i);
            auto request=xiao.push(i,ms,op,cl,d);
            assert(unsigned(request)==kind);
            if(request==Request::start)++wakes;
            if(request==Request::cancel)++cancels;
            if(kind){
                uint8_t bytes[98];
                for(auto& b:bytes){unsigned v;in>>v;assert(in && v<256);b=uint8_t(v);}
                int label=body.push(bytes,98,ms,bank);
                assert(label==answer);
                if(label>=0)++hits;
            }
            ++count;
        }
    }
    std::cout<<count<<" frames, "<<wakes<<" starts, "<<hits<<" candidates, "<<cancels<<" cancels\n";
    assert(count==2400);
}
