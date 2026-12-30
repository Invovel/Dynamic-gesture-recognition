#include "../esp32/xiao/student.hpp"
#include "../esp32/stackchan/review.hpp"
#include <cstdio>
#include <cassert>
#include <cmath>
using namespace gesture;
int main(){
    static student::Workspace work;
    unsigned n=0; float maximum=0,delta=0;
    FILE *f=std::fopen("Database/edge_v1/parity.bin","rb");
    assert(f);
    uint8_t a[6144];
    float expected[29],v[29];
    while(std::fread(a,1,sizeof a,f)==sizeof a){
        assert(std::fread(expected,1,sizeof expected,f)==sizeof expected);
        student::infer(work,a,v);
        for(int j=0;j<29;j++){
            float e=std::fabs(v[j]-expected[j]);assert(std::isfinite(e));
            if(e>maximum)maximum=e;
            delta+=e;
        }
        n++;
    }
    std::fclose(f);
    std::printf("images=%u maximum=%.8f mean=%.9f scratch=%u\n",n,maximum,delta/(29*n),unsigned(sizeof(work)));
    assert(n==101 && maximum<.0001f);
    Frame r[3]{};
    assert(review::check(r,3,true,false)==review::Hint::unknown);
    assert(review::check(r,3,false,false)==review::Hint::unknown);
    assert(review::check(r,3,true,true)==review::Hint::unknown);
    auto& w=review_weights::entries;
    int supported=0;
    for(unsigned i=0;i<sizeof(w);i+=7){
        review::Features x{};
        for(int j=0;j<6;j++)x.q[j]=w[i+j+1];
        int cls=int(review::lookup(x));
        assert(!cls || cls==w[i]);
        supported+=cls!=0;
    }
    std::printf("dictionary=%u bytes accepted prototypes=%d\n",unsigned(sizeof w),supported);
    assert(supported>0);
    f=std::fopen("Database/edge_v1/review_test.bin","rb");assert(f);
    uint8_t header[4];int total=0,match=0,positive=0;
    while(std::fread(header,1,4,f)==4){
        Frame frames[96]{};
        assert(header[0]<=96);
        for(int i=0;i<header[0];++i){
            uint8_t data[74];assert(std::fread(data,1,74,f)==74);
            Point points[14]{};
            for(int j=0;j<14;++j){
                auto t=data+4+j*5;
                points[j]={uint16_t(get(t,2)),uint16_t(get(t+2,2)),t[4]};
            }
            frames[i]=from14(points,i,get(data,4));
        }
        int cls=int(review::check(frames,header[0],header[1],header[2]));
        total++;match+=cls==header[3];positive+=cls!=0;
    }
    std::fclose(f);
    std::printf("review agreement=%d/%d supported=%d\n",match,total,positive);
    assert(total==262 && match==total);
}
