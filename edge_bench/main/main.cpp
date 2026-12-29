#include "xiao/student.hpp"
#include "stackchan/review.hpp"
#include "esp_timer.h"
#include <cstdio>
static gesture::student::Workspace work;
static uint8_t img[96*64];
extern "C" void app_main(){
    // No pin access. Synthetic 8-bit texture for kernel timing only.
    for(unsigned i=0;i<sizeof(img);++i)img[i]=uint8_t((i*37u)^(i>>4));
    gesture::Frame frames[5]{};
    for(int i=0;i<25;i++){
        img[i]^=1;
        auto start=esp_timer_get_time();
        frames[i%5]=gesture::student::annotate(work,img,i,i*100);
        auto stop=esp_timer_get_time();
        auto packet=gesture::encode(frames[i%5]);
        printf("trial=%d inference_us=%lld palm=%u bytes=%u\n",i,(long long)(stop-start),frames[i%5].points[14].x,unsigned(sizeof(packet)));
        if(i%5==4) printf("synthetic review hint=%u\n",unsigned(gesture::review::check(frames,5,true,false)));
    }
}
