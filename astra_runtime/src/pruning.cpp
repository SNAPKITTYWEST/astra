#include "astra.hpp"
namespace astra {
struct PruneRule{double threshold=0;bool enabled=false;};
static bool zero(double v,double t){return std::abs(v)<=t;}
}
