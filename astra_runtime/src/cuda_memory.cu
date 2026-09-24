#include "astra.hpp"
namespace astra {
void CudaMemory::check(cudaError_t e,const char*expr,const char*f,int line){if(e!=cudaSuccess)throw std::runtime_error(std::string("CUDA error ")+expr+" @ "+f+":"+std::to_string(line)+": "+cudaGetErrorString(e));}
DeviceBuffer::DeviceBuffer(size_t n,cudaStream_t s):bytes(n),stream(s){ASTRA_CUDA(cudaMalloc(&ptr,n));}
DeviceBuffer::DeviceBuffer(DeviceBuffer&&o)noexcept:ptr(o.ptr),bytes(o.bytes),stream(o.stream){o.ptr=nullptr;o.bytes=0;}
DeviceBuffer&DeviceBuffer::operator=(DeviceBuffer&&o)noexcept{if(this!=&o){if(ptr)cudaFree(ptr);ptr=o.ptr;bytes=o.bytes;stream=o.stream;o.ptr=nullptr;o.bytes=0;}return *this;}
DeviceBuffer::~DeviceBuffer(){if(ptr)cudaFree(ptr);}
DeviceBuffer CudaMemory::allocate(size_t n,cudaStream_t s){return DeviceBuffer(n,s);}
void CudaMemory::copy_h2d(void*d,const void*s,size_t n,cudaStream_t st){ASTRA_CUDA(cudaMemcpyAsync(d,s,n,cudaMemcpyHostToDevice,st));}
void CudaMemory::copy_d2h(void*d,const void*s,size_t n,cudaStream_t st){ASTRA_CUDA(cudaMemcpyAsync(d,s,n,cudaMemcpyDeviceToHost,st));}
}
