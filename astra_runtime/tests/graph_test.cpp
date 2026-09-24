#include "astra.hpp"
#include <cassert>
int main(){astra::OperatorGraph g;g.add({"a", "input",{}, {},{}});g.add({"b","op",{}, {},{}});g.edge("a","b");auto t=g.topo();assert(t.size()==2);}
