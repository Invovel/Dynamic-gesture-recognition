// XIAO S3 Sense. Commands P = points, L = model inputs, V = inputs + raw sensor.
// No recognition, whitelist, image persistence, networking or HID on the board.
#include "esp_camera.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/usb_serial_jtag.h"
#include "xiao/roi.hpp"
#include "background.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace {
gesture::student::Workspace work;
uint8_t patch[6144],overview[6144];

esp_err_t init() {
    camera_config_t c{};
    c.pin_pwdn=-1;c.pin_reset=-1;c.pin_xclk=10;c.pin_sccb_sda=40;c.pin_sccb_scl=39;
    c.pin_d0=15;c.pin_d1=17;c.pin_d2=18;c.pin_d3=16;c.pin_d4=14;c.pin_d5=12;c.pin_d6=11;c.pin_d7=48;
    c.pin_vsync=38;c.pin_href=47;c.pin_pclk=13;c.xclk_freq_hz=20000000;
    c.ledc_timer=LEDC_TIMER_0;c.ledc_channel=LEDC_CHANNEL_0;
    c.pixel_format=PIXFORMAT_GRAYSCALE;
    c.frame_size=FRAMESIZE_QVGA;
    c.fb_count=1;
    c.fb_location=CAMERA_FB_IN_PSRAM;
    c.grab_mode=CAMERA_GRAB_WHEN_EMPTY;
    auto rc=esp_camera_init(&c);
    if(rc!=ESP_OK)return rc;
    auto sensor=esp_camera_sensor_get();
    // Keep AEC/AGC in the loop. Lower the OV3660 target before clipping,
    // instead of subtracting brightness from already saturated grayscale.
    if(!sensor || sensor->id.PID!=0x3660 ||
       sensor->set_exposure_ctrl(sensor,1) || sensor->set_gain_ctrl(sensor,1) ||
       sensor->set_ae_level(sensor,-1)){
        esp_camera_deinit();
        return ESP_FAIL;
    }
    return ESP_OK;
}
bool send(const void *p,size_t n) {
    auto src=static_cast<const uint8_t*>(p);
    while(n){
        const size_t chunk=std::min(n,size_t(2048));
        if(usb_serial_jtag_write_bytes(src,chunk,pdMS_TO_TICKS(1800))!=int(chunk))return false;
        src+=chunk;n-=chunk;
    }
    return true;
}
struct Header {
    char magic[4];
    uint32_t mode,pid,seq,stamp,got,vision,orientation,previous_tx,size,gray,edge;
};
struct Detail {float coarse,local;uint16_t x,y,w,h;};
static_assert(sizeof(Header)==48 && sizeof(Detail)==16);
void stream(char mode){
    background::clear();
    int64_t freeze=0;
    auto sensor=esp_camera_sensor_get();
    const unsigned pid=sensor->id.PID;
    const auto deadline=esp_timer_get_time()+180000000;
    unsigned last_tx=0;
    for(unsigned i=0;esp_timer_get_time()<deadline;++i){
        char cmd;
        if(usb_serial_jtag_read_bytes(&cmd,1,0)>0){
            if(cmd=='0'||cmd=='1'){
                if(sensor->set_ae_level(sensor,-int(cmd-'0')))break;
            }else if(cmd=='C'){
                background::clear();
                background::state=1;
                freeze=esp_timer_get_time()+5000000;
            }else if(cmd && strchr("PLV",cmd))mode=cmd;
            else break;
        }
        if(background::state==1 && esp_timer_get_time()>=freeze && background::count>=2)
            background::state=2;
        const bool video=mode=='V', detail=mode!='P';
        auto fb=esp_camera_fb_get();
        if(!fb){printf("FRAME_TIMEOUT\n");break;}
        if(fb->width!=320||fb->height!=240||fb->len<76800||fb->format!=PIXFORMAT_GRAYSCALE){
            esp_camera_fb_return(fb);printf("FORMAT_ERROR\n");break;
        }
        Header h{{'G','S','9','!'},unsigned(mode),pid,i,
            uint32_t(fb->timestamp.tv_sec*1000000ULL+fb->timestamp.tv_usec),
            uint32_t(esp_timer_get_time()),0,180u|0x30000u|(unsigned(background::state)<<20)|
                (unsigned(-sensor->status.ae_level)<<24),last_tx,84,0,0};
        auto img=fb->buf+320*30;
        uint32_t dark=0,bright=0;
        for(int k=0;k<57600;k+=16){
            h.gray+=img[k];h.edge+=abs(int(img[k])-int(img[k+1]));
            bright+=img[k]>=250;
            dark+=img[k]<=5;
        }
        // 3600 samples. The sums fit in 20 bits, the counts in 12.
        h.gray|=bright<<20;
        h.edge|=dark<<20;
        gesture::student::RoiTrace trace{};
        trace.overview=overview;
        auto start=esp_timer_get_time();
        // Rotate both model inputs by 180 degrees for this mount. The diagnostic
        // raw buffer stays untouched, so the host can verify both transformations.
        auto f=gesture::student::annotate_roi(work,patch,img,320,180,i,h.stamp/1000,detail?&trace:nullptr,true,
                                            background::state?background::locate:nullptr);
        if(trace.coarse<0 && trace.w)h.orientation|=0x40000u;
        h.vision=esp_timer_get_time()-start;
        const auto packet=gesture::encode(f);
        Detail d{trace.coarse,trace.local,trace.x,trace.y,trace.w,trace.h};
        if(detail)h.size+=sizeof(d)+sizeof(overview)+(d.w?sizeof(patch):0);
        if(video)h.size+=76800;
        if(!video)esp_camera_fb_return(fb);
        auto begin=esp_timer_get_time();
        bool ok=send(&h,sizeof h)&&send(packet.data,sizeof packet.data);
        if(detail)ok=ok&&send(&d,sizeof d)&&send(overview,sizeof overview)&&(!d.w||send(patch,sizeof patch));
        if(video){ok=ok&&send(fb->buf,76800);esp_camera_fb_return(fb);}
        if(!ok)break;
        last_tx=esp_timer_get_time()-begin;
    }
}
}
extern "C" void app_main(){
    usb_serial_jtag_driver_config_t cfg{};
    cfg.rx_buffer_size=256;cfg.tx_buffer_size=8192;
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&cfg));
    for(;;){
        char mode=0;
        if(usb_serial_jtag_read_bytes(&mode,1,pdMS_TO_TICKS(500))!=1 || !mode || !strchr("PLV",mode))continue;
        auto err=init();
        if(err!=ESP_OK){printf("INIT_ERROR %d\n",int(err));continue;}
        stream(mode);
        background::clear();
        esp_camera_deinit();
    }
}
