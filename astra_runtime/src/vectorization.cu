#include "astra.hpp"
namespace astra {
__global__ void copy_vec(const float*x,float*y,size_t n){size_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=x[i];}
}
