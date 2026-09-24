#include "astra.hpp"
namespace astra {
__global__ void rope_k(float*q,float*k,int seq,int head,float base){int i=blockIdx.x*blockDim.x+threadIdx.x;int total=seq*head;if(i>=total)return;int p=i/head,d=i%head;if(d+1>=head)return;float a=powf(base,-2.f*(d/2)/(float)head)*p;float cs=cosf(a),sn=sinf(a);float x=q[i],y=q[i+1];q[i]=x*cs-y*sn;q[i+1]=x*sn+y*cs;x=k[i];y=k[i+1];k[i]=x*cs-y*sn;k[i+1]=x*sn+y*cs;}
void launch_rope(float*q,float*k,int s,int h,float b,cudaStream_t st){rope_k<<<(s*h+255)/256,256,0,st>>>(q,k,s,h,b);ASTRA_CUDA(cudaGetLastError());}
}
