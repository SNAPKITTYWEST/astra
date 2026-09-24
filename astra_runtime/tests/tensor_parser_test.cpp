#include "astra.hpp"
#include <cassert>
int main(){astra::TensorRegistry r;astra::TensorMetadata m;m.tensor_id="test";m.name="test";m.shape.dims={2,3};m.dtype=astra::DType::FP32;m.bytes=24;r.add(m);assert(r.contains("test"));assert(r.get("test").shape.elements()==6);}
