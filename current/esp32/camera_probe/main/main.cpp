#include "esp_camera.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "xiao/roi.hpp"
#include <cstdio>
static gesture::student::Workspace work;
static uint8_t small[6144];
extern "C" void app_main(){
    camera_config_t c{};
    c.pin_pwdn=-1;c.pin_reset=-1;c.pin_xclk=10;c.pin_sccb_sda=40;c.pin_sccb_scl=39;
    c.pin_d0=15;c.pin_d1=17;c.pin_d2=18;c.pin_d3=16;c.pin_d4=14;c.pin_d5=12;c.pin_d6=11;c.pin_d7=48;
    c.pin_vsync=38;c.pin_href=47;c.pin_pclk=13;c.xclk_freq_hz=20000000;
    c.ledc_timer=LEDC_TIMER_0;c.ledc_channel=LEDC_CHANNEL_0;c.pixel_format=PIXFORMAT_GRAYSCALE;
    c.frame_size=FRAMESIZE_QVGA;c.fb_count=2;c.fb_location=CAMERA_FB_IN_PSRAM;c.grab_mode=CAMERA_GRAB_LATEST;
    esp_err_t err=esp_camera_init(&c);
    if(err!=ESP_OK){printf("CAMERA_ERROR %d\n",int(err));return;}
    auto sensor=esp_camera_sensor_get();
    printf("XIAO PID=%04x QVGA center16x9\n",sensor->id.PID);
    for(unsigned i=0;;i++){
        camera_fb_t* fb=esp_camera_fb_get();
        if(!fb){printf("FRAME_TIMEOUT\n");vTaskDelay(pdMS_TO_TICKS(200));continue;}
        if(fb->width!=320||fb->height!=240||fb->len<76800||fb->format!=PIXFORMAT_GRAYSCALE){
            esp_camera_fb_return(fb);printf("FORMAT_ERROR\n");return;}
        auto p=fb->buf+320*30;
        uint32_t sum=0,black=0,white=0,edge=0;
        for(int j=0;j<57600;j++){
            sum+=p[j];black+=p[j]<=5;white+=p[j]>=250;
            if(j%320)edge+=abs(int(p[j])-int(p[j-1]));
        }
        auto start=esp_timer_get_time();
        auto f=gesture::student::annotate_roi(work,small,p,320,180,i,uint32_t(start/1000));
        auto cost=esp_timer_get_time()-start;
        esp_camera_fb_return(fb);
        printf("PROBE,%u,%lld,%u,%u,%u,%u,%lld,%u\n",i,(long long)start,
          unsigned(sum/57600),unsigned(black),unsigned(white),unsigned(edge/57420),(long long)cost,unsigned(f.points[14].quality));
        vTaskDelay(pdMS_TO_TICKS(15));
    }
}
