#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <openssl/sha.h>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
#include <functional>
#include <mutex>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstring>
#include <iostream>

namespace astra {
namespace fs=std::filesystem;

enum class DType { Unknown, FP32, FP16, BF16, FP8E4M3, FP8E5M2, INT8, INT4, UINT8, INT32, INT64 };
enum class Layout { Unknown, RowMajor, ColumnMajor, Strided, Contiguous };
enum class Role { Unknown, Input, Output, Weight, Bias, NormScale, NormBias, Embedding, QWeight, KWeight, VWeight, OWeight, MLPWeight, GateWeight, UpWeight, DownWeight, Positional, State };
std::string dtype_name(DType); size_t dtype_size(DType);

struct Shape { std::vector<int64_t> dims; uint64_t elements() const; int rank() const { return (int)dims.size(); } };
struct Stride { std::vector<int64_t> dims; };
struct TensorDigest { std::array<unsigned char,SHA256_DIGEST_LENGTH> bytes{}; std::string hex() const; };
struct TensorMetadata {
 std::string tensor_id, source, path, name;
 Shape shape; Stride stride; DType dtype=DType::Unknown; Layout layout=Layout::Unknown; Role role=Role::Unknown;
 std::string parameter_group; uint64_t offset=0, bytes=0; TensorDigest digest{}; bool digest_valid=false;
};
struct TensorView { TensorMetadata meta; const std::byte* data=nullptr; size_t size=0; };

class TensorRegistry {
 std::unordered_map<std::string,TensorMetadata> by_id_; std::unordered_map<std::string,std::string> by_name_; mutable std::mutex mu_;
 public: void add(TensorMetadata); bool contains(std::string_view) const; TensorMetadata get(std::string_view) const; std::vector<TensorMetadata> all() const;
};

struct OperatorInput { std::string tensor_id; };
struct OperatorOutput { std::string tensor_id; };
struct OperatorAttributes { std::unordered_map<std::string,std::string> values; };
struct Operator { std::string id,type; std::vector<OperatorInput> inputs; std::vector<OperatorOutput> outputs; OperatorAttributes attrs; };
struct ExecutionNode { std::string id,operator_id; };
struct ExecutionEdge { std::string from,to; };
class OperatorGraph { std::unordered_map<std::string,Operator> ops_; std::vector<ExecutionEdge> edges_;
 public: void add(Operator); void edge(std::string,std::string); const Operator& get(const std::string&) const; std::vector<Operator> all() const; std::vector<ExecutionEdge> edges() const; std::vector<std::string> topo() const;
};

struct Artifact { fs::path path; uint64_t bytes=0; std::string kind; };
class ResourceDiscovery { public: std::vector<Artifact> scan(const std::vector<fs::path>&) const; static std::vector<fs::path> default_roots(); };
class TensorParser { public: virtual ~TensorParser()=default; virtual bool accepts(const fs::path&) const=0; virtual void parse(const fs::path&,TensorRegistry&) const=0; };
class SafetensorsParser final: public TensorParser { public: bool accepts(const fs::path&) const override; void parse(const fs::path&,TensorRegistry&) const override; };
class GGUFParser final: public TensorParser { public: bool accepts(const fs::path&) const override; void parse(const fs::path&,TensorRegistry&) const override; };
class RawParser final: public TensorParser { public: bool accepts(const fs::path&) const override; void parse(const fs::path&,TensorRegistry&) const override; };
class ParserDispatcher { std::vector<std::unique_ptr<TensorParser>> ps_; public: ParserDispatcher(); void parse(const fs::path&,TensorRegistry&) const; };

struct DeviceBuffer { void* ptr=nullptr; size_t bytes=0; cudaStream_t stream=nullptr; DeviceBuffer()=default; DeviceBuffer(size_t,cudaStream_t); DeviceBuffer(const DeviceBuffer&)=delete; DeviceBuffer& operator=(const DeviceBuffer&)=delete; DeviceBuffer(DeviceBuffer&&) noexcept; DeviceBuffer& operator=(DeviceBuffer&&) noexcept; ~DeviceBuffer(); };
class CudaMemory { public: static void check(cudaError_t,const char*,const char*,int); static DeviceBuffer allocate(size_t,cudaStream_t=0); static void copy_h2d(void*,const void*,size_t,cudaStream_t=0); static void copy_d2h(void*,const void*,size_t,cudaStream_t=0); };
#define ASTRA_CUDA(x) ::astra::CudaMemory::check((x),#x,__FILE__,__LINE__)

class CublasBackend { cublasHandle_t h_=nullptr; public: CublasBackend(); ~CublasBackend(); void stream(cudaStream_t); void gemm_fp32(bool,bool,int,int,int,const float*,const float*,int,const float*,int,float*,int); cublasHandle_t handle() const{return h_;} };
class CublasLtBackend { cublasLtHandle_t h_=nullptr; public: CublasLtBackend(); ~CublasLtBackend(); void matmul_fp32(const float*,const float*,float*,int,int,int,bool,bool,cudaStream_t); };

void launch_rmsnorm(const float*,const float*,float*,int,int,float,cudaStream_t);
void launch_layernorm(const float*,const float*,const float*,float*,int,int,float,cudaStream_t);
void launch_softmax(const float*,float*,int,int,cudaStream_t);
void launch_causal_softmax(const float*,float*,int,int,cudaStream_t);
void launch_residual(const float*,const float*,float*,size_t,cudaStream_t);
void launch_silu(const float*,float*,size_t,cudaStream_t);
void launch_gelu(const float*,float*,size_t,cudaStream_t);
void launch_rope(float*,float*,int,int,float,cudaStream_t);

struct RuntimeModel { TensorRegistry tensors; OperatorGraph graph; };
class NeuralRuntime { RuntimeModel m_; CublasBackend blas_; CublasLtBackend blt_; public: RuntimeModel& model(){return m_;} void discover(const std::vector<fs::path>&); void execute(); };
std::string sha256_file(const fs::path&); std::string sha256_bytes(std::span<const std::byte>);
void write_worm_record(const fs::path&,std::string_view,std::string_view);
uint64_t proof_of_work(std::string_view,uint32_t);
}
