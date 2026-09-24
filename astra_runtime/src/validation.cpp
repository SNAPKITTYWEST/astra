#include "astra.hpp"
#include <iomanip>
namespace astra {
std::string sha256_bytes(std::span<const std::byte>b){unsigned char out[SHA256_DIGEST_LENGTH];SHA256_CTX c;SHA256_Init(&c);SHA256_Update(&c,b.data(),b.size());SHA256_Final(out,&c);static const char*h="0123456789abcdef";std::string s;for(auto x:out){s+=h[x>>4];s+=h[x&15];}return s;}
std::string sha256_file(const fs::path&p){std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("open digest");SHA256_CTX c;SHA256_Init(&c);std::array<char,1<<20>b;while(f){f.read(b.data(),b.size());auto n=f.gcount();if(n)SHA256_Update(&c,b.data(),n);}unsigned char out[SHA256_DIGEST_LENGTH];SHA256_Final(out,&c);static const char*h="0123456789abcdef";std::string s;for(auto x:out){s+=h[x>>4];s+=h[x&15];}return s;}
void write_worm_record(const fs::path&p,std::string_view event,std::string_view payload){std::ofstream f(p,std::ios::app);if(!f)throw std::runtime_error("worm open");std::string line=std::string(event)+"|"+std::string(payload);f<<sha256_bytes(std::as_bytes(std::span(line.data(),line.size())))<<"|"<<line<<"\n";}
uint64_t proof_of_work(std::string_view s,uint32_t bits){for(uint64_t n=0;;n++){std::string x=std::string(s)+":"+std::to_string(n);auto h=sha256_bytes(std::as_bytes(std::span(x.data(),x.size())));uint32_t full=bits/4;bool ok=true;for(uint32_t i=0;i<full;i++)if(h[i]!='0')ok=false;if(ok)return n;}}
}
