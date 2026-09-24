#include "astra.hpp"
namespace astra {
static __global__ void residual_k(const float*a,const float*b,float*c,size_t n){size_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)c[i]=a[i]+b[i];}
static __global__ void silu_k(const float*x,float*y,size_t n){size_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){float v=x[i];y[i]=v/(1.f+expf(-v));}}
static __global__ void gelu_k(const float*x,float*y,size_t n){size_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){float v=x[i];y[i]=0.5f*v*(1.f+erff(v*0.7071067811865475f));}}
void launch_residual(const float*a,const float*b,float*c,size_t n,cudaStream_t s){residual_k<<<(n+255)/256,256,0,s>>>(a,b,c,n);ASTRA_CUDA(cudaGetLastError());}
void launch_silu(const float*x,float*y,size_t n,cudaStream_t s){silu_k<<<(n+255)/256,256,0,s>>>(x,y,n);ASTRA_CUDA(cudaGetLastError());}
void launch_gelu(const float*x,float*y,size_t n,cudaStream_t s){gelu_k<<<(n+255)/256,256,0,s>>>(x,y,n);ASTRA_CUDA(cudaGetLastError());}
}
