#include "astra.hpp"
namespace astra {
CublasBackend::CublasBackend(){auto e=cublasCreate(&h_);if(e!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublasCreate failed");}
CublasBackend::~CublasBackend(){if(h_)cublasDestroy(h_);}
void CublasBackend::stream(cudaStream_t s){if(cublasSetStream(h_,s)!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublasSetStream failed");}
void CublasBackend::gemm_fp32(bool ta,bool tb,int m,int n,int k,const float*a,int lda,const float*b,int ldb,float*c,int ldc){float al=1,beta=0;auto st=cublasSgemm(h_,ta?CUBLAS_OP_T:CUBLAS_OP_N,tb?CUBLAS_OP_T:CUBLAS_OP_N,m,n,k,&al,a,lda,b,ldb,&beta,c,ldc);if(st!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublasSgemm failed");}
}
