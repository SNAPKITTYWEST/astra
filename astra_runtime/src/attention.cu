#include "astra.hpp"
namespace astra {
__global__ void mask_k(float*x,int n,int d){int i=blockIdx.x*blockDim.x+threadIdx.x;int total=n*n;if(i>=total)return;int r=i/n,c=i%n;if(c>r)x[i]=-CUDART_INF_F;else x[i]/=sqrtf((float)d);}
__global__ void softmax_k(const float*x,float*y,int rows,int cols){int r=blockIdx.x;if(r>=rows)return;__shared__ float m,s;float mx=-CUDART_INF_F;for(int c=threadIdx.x;c<cols;c+=blockDim.x)mx=max(mx,x[r*cols+c]);if(threadIdx.x==0)m=mx;__syncthreads();float z=0;for(int c=threadIdx.x;c<cols;c+=blockDim.x)z+=expf(x[r*cols+c]-m);if(threadIdx.x==0)s=z;__syncthreads();for(int c=threadIdx.x;c<cols;c+=blockDim.x)y[r*cols+c]=expf(x[r*cols+c]-m)/s;}
void launch_softmax(const float*x,float*y,int r,int c,cudaStream_t s){softmax_k<<<r,256,0,s>>>(x,y,r,c);ASTRA_CUDA(cudaGetLastError());}
void launch_causal_softmax(const float*x,float*y,int n,int d,cudaStream_t s){mask_k<<<(n*n+255)/256,256,0,s>>>((float*)x,n,d);ASTRA_CUDA(cudaGetLastError());softmax_k<<<n,256,0,s>>>(x,y,n,n);ASTRA_CUDA(cudaGetLastError());}
}
