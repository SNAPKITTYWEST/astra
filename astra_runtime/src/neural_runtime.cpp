#include "astra.hpp"
namespace astra {
void NeuralRuntime::discover(const std::vector<fs::path>&roots){ResourceDiscovery rd;ParserDispatcher pd;for(auto&a:rd.scan(roots)){try{pd.parse(a.path,m_.tensors);}catch(const std::exception&e){std::cerr<<"parser: "<<a.path<<": "<<e.what()<<"\n";}}}
void NeuralRuntime::execute(){for(auto&t:m_.tensors.all())if(t.shape.elements()==0&&t.dtype!=DType::Unknown)throw std::runtime_error("invalid tensor: "+t.tensor_id);}
}
