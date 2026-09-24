#include "astra.hpp"
namespace astra {
std::string dtype_name(DType d){switch(d){case DType::FP32:return "fp32";case DType::FP16:return "fp16";case DType::BF16:return "bf16";case DType::FP8E4M3:return "fp8e4m3";case DType::FP8E5M2:return "fp8e5m2";case DType::INT8:return "int8";case DType::INT4:return "int4";case DType::UINT8:return "uint8";case DType::INT32:return "int32";case DType::INT64:return "int64";default:return "unknown";}}
size_t dtype_size(DType d){switch(d){case DType::FP32:case DType::INT32:return 4;case DType::FP16:case DType::BF16:return 2;case DType::INT64:return 8;case DType::INT8:case DType::UINT8:case DType::FP8E4M3:case DType::FP8E5M2:return 1;case DType::INT4:return 1;default:return 0;}}
uint64_t Shape::elements() const { if(dims.empty()) return 0; uint64_t n=1; for(auto d:dims){if(d<0) throw std::runtime_error("negative tensor dimension"); n*=static_cast<uint64_t>(d);} return n; }
std::string TensorDigest::hex() const { static const char* h="0123456789abcdef"; std::string s; s.reserve(64); for(auto b:bytes){s.push_back(h[b>>4]);s.push_back(h[b&15]);}return s;}
void TensorRegistry::add(TensorMetadata m){std::scoped_lock l(mu_); if(m.tensor_id.empty()) throw std::runtime_error("empty tensor id"); if(by_id_.contains(m.tensor_id)) throw std::runtime_error("duplicate tensor id: "+m.tensor_id); if(!m.name.empty()&&by_name_.contains(m.name)) throw std::runtime_error("duplicate tensor name: "+m.name); by_name_[m.name]=m.tensor_id; by_id_.emplace(m.tensor_id,std::move(m));}
bool TensorRegistry::contains(std::string_view id) const {std::scoped_lock l(mu_);return by_id_.contains(std::string(id));}
TensorMetadata TensorRegistry::get(std::string_view id) const {std::scoped_lock l(mu_);auto i=by_id_.find(std::string(id));if(i==by_id_.end())throw std::out_of_range("tensor not found");return i->second;}
std::vector<TensorMetadata> TensorRegistry::all() const {std::scoped_lock l(mu_);std::vector<TensorMetadata> r; r.reserve(by_id_.size());for(auto&[k,v]:by_id_)r.push_back(v);std::sort(r.begin(),r.end(),[](auto&a,auto&b){return a.tensor_id<b.tensor_id;});return r;}
}
