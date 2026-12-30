#include "esp_camera.h"
#include "esp_timer.h"
#include "jpeg_decoder.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/usb_serial_jtag.h"
#include "xiao/roi.hpp"
#include <cstdio>
#include <cstring>
#include "models.hpp"

static gesture::student::Workspace work;
static uint8_t small[6144];
static uint8_t *rgb;

static bool decode(camera_fb_t *fb){
    esp_jpeg_image_cfg_t cfg{};
    cfg.indata=fb->buf;
    cfg.indata_size=fb->len;
    cfg.outbuf=rgb;
    cfg.outbuf_size=320*240*3;
    cfg.out_format=JPEG_IMAGE_FORMAT_RGB888;
    cfg.out_scale=JPEG_IMAGE_SCALE_0;
    esp_jpeg_image_output_t result{};
    if(esp_jpeg_decode(&cfg,&result)!=ESP_OK || result.width!=320 || result.height!=240)return false;
    for(int i=0;i<320*240;i++){
        auto p=rgb+i*3;
        rgb[i]=(77*p[0]+150*p[1]+29*p[2]+128)>>8;
    }
    return true;
}

static esp_err_t start_camera(bool jpeg) {
    camera_config_t c{};
    c.pin_pwdn=-1;c.pin_reset=-1;c.pin_xclk=10;c.pin_sccb_sda=40;c.pin_sccb_scl=39;
    c.pin_d0=15;c.pin_d1=17;c.pin_d2=18;c.pin_d3=16;c.pin_d4=14;c.pin_d5=12;c.pin_d6=11;c.pin_d7=48;
    c.pin_vsync=38;c.pin_href=47;c.pin_pclk=13;c.xclk_freq_hz=20000000;
    c.ledc_timer=LEDC_TIMER_0;c.ledc_channel=LEDC_CHANNEL_0;
    c.pixel_format=jpeg?PIXFORMAT_JPEG:PIXFORMAT_GRAYSCALE;
    c.frame_size=FRAMESIZE_QVGA;
    c.jpeg_quality=12;
    c.fb_count=jpeg?2:1;
    c.fb_location=CAMERA_FB_IN_PSRAM;
    c.grab_mode=jpeg?CAMERA_GRAB_LATEST:CAMERA_GRAB_WHEN_EMPTY;
    return esp_camera_init(&c);
}

static bool send(const void *p, size_t n) {
    auto bytes=static_cast<const uint8_t*>(p);
    while(n){
        const size_t chunk=std::min(n,size_t(2048));
        if(usb_serial_jtag_write_bytes(bytes,chunk,pdMS_TO_TICKS(500))!=int(chunk))return false;
        bytes+=chunk;n-=chunk;
    }
    return true;
}

// Local RAM replay of identical 320x180 crops. Exclude USB upload from timing.
// Never write uploaded bytes to flash. The host waits for each block ack.
static bool receive(void *p,size_t n) {
    auto dst=static_cast<uint8_t*>(p);
    while(n){
        int got=usb_serial_jtag_read_bytes(dst,n,pdMS_TO_TICKS(1500));
        if(got<=0)return false;
        dst+=got;n-=got;
    }
    return true;
}
static void replay(){
    bench::reset();
    if(!send("READY9",6))return;
    for(unsigned i=0;i<512;i++){
        char tag;
        if(!receive(&tag,1)||tag!='F')return;
        for(int k=0;k<57600;k+=3200){
            if(!receive(rgb+k,3200)||!send("K",1))return;
        }
        uint8_t out[96]{};
        auto start=esp_timer_get_time();
        auto f=gesture::student::annotate_roi(work,small,rgb,320,180,i,start/1000);
        auto mid=esp_timer_get_time();
        bench::predict(f,out+84);
        gesture::put(out+88,mid-start,4);
        gesture::put(out+92,esp_timer_get_time()-mid,4);
        auto pkt=gesture::encode(f);
        memcpy(out,pkt.data,84);
        if(!send(out,sizeof out))return;
    }
}

// All times in us on the same device clock. Unsigned subtraction permits wrap.
struct Header {
    char magic[4];
    uint32_t mode,pid,seq,stamp,got,vision,model,previous_tx,size,gray,edge;
};
extern "C" void app_main() {
    usb_serial_jtag_driver_config_t cfg{};
    cfg.rx_buffer_size=8192;
    cfg.tx_buffer_size=4096;
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&cfg));
    rgb=(uint8_t*)heap_caps_malloc(320*240*3,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    if(!rgb)return;
    for (;;) {
        char mode=0;
        if(usb_serial_jtag_read_bytes(&mode,1,pdMS_TO_TICKS(500))!=1 || !mode)continue;
        if(mode=='R'){replay();memset(rgb,0,57600);continue;}
        if(!strchr("CJAPBDE",mode))continue;
        const bool local_jpeg=mode=='D'||mode=='E';
        const bool jpeg=mode=='J'||mode=='A'||local_jpeg;
        auto err=start_camera(jpeg);
        if(err!=ESP_OK){
            printf("INIT_ERROR %d\n",int(err));
            continue;
        }
        unsigned pid=esp_camera_sensor_get()->id.PID;
        unsigned tx=0;
        bench::reset();
        auto deadline=esp_timer_get_time()+90000000;
        for(unsigned i=0;esp_timer_get_time()<deadline;++i){
            char stop;
            if(usb_serial_jtag_read_bytes(&stop,1,0)>0)break;
            camera_fb_t *fb=esp_camera_fb_get();
            if(!fb){printf("FRAME_TIMEOUT\n");break;}
            Header h{{'G','S','9','!'},unsigned(mode),pid,i,
                uint32_t(fb->timestamp.tv_sec*1000000ULL+fb->timestamp.tv_usec),
                uint32_t(esp_timer_get_time()),0,0,tx,0,0,0};
            gesture::Packet packet{};
            uint8_t out[92]{};
            const uint8_t *data=fb->buf;
            if(fb->width!=320||fb->height!=240||(!jpeg && (fb->len<76800||fb->format!=PIXFORMAT_GRAYSCALE))){
                esp_camera_fb_return(fb);printf("FORMAT_ERROR\n");break;
            }
            if(mode=='A')h.size=fb->len;
            if(local_jpeg && !decode(fb)){
                esp_camera_fb_return(fb);
                bench::reset();
                continue;
            }
            if(!jpeg||local_jpeg){
                auto p=(local_jpeg?rgb:fb->buf)+320*30;
                for(int k=0;k<57600;k+=16){
                    h.gray+=p[k];h.edge+=abs(int(p[k])-int(p[k+1]));
                }
                if(mode=='P'||mode=='B'||local_jpeg){
                    auto start=esp_timer_get_time();
                    auto f=gesture::student::annotate_roi(work,small,p,320,180,i,h.stamp/1000);
                    auto end=esp_timer_get_time();
                    h.vision=end-start;
                    packet=gesture::encode(f);
                    memcpy(out,packet.data,84);
                    h.size=84;data=out;
                    if(mode=='B'||mode=='E'){
                        bench::predict(f,out+84);
                        h.model=esp_timer_get_time()-end;
                        h.size+=4;
                    }
                    if(local_jpeg){
                        gesture::put(out+h.size,uint32_t(start)-h.got,4);
                        h.size+=4;
                    }
                }
            }
            if(mode!='A')esp_camera_fb_return(fb);
            auto begin=esp_timer_get_time();
            bool ok=send(&h,sizeof h)&&(!h.size||send(data,h.size));
            if(mode=='A')esp_camera_fb_return(fb);
            if(!ok)break;
            tx=esp_timer_get_time()-begin;
        }
        esp_camera_deinit();
    }
}
