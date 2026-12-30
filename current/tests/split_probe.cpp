// Local parity check of the same two INT8 passes as the S3.
#include "../esp32/xiao/roi.hpp"
using namespace gesture::student;
extern "C" __declspec(dllexport) void probe(unsigned char *input,float *out,int stage){
    Workspace ws;
    float p[29];
    if(stage==1)infer(ws,input,p);
    else refine(ws,input,p);
    for(int k=0;k<29;k++)out[k]=p[k];
}
