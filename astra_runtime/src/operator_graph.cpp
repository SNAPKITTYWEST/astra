#include "astra.hpp"
#include <queue>
namespace astra {
void OperatorGraph::add(Operator o){if(o.id.empty())throw std::runtime_error("empty operator id");if(ops_.contains(o.id))throw std::runtime_error("duplicate operator");ops_.emplace(o.id,std::move(o));}
void OperatorGraph::edge(std::string a,std::string b){if(!ops_.contains(a)||!ops_.contains(b))throw std::runtime_error("edge references absent operator");edges_.push_back({std::move(a),std::move(b)});}
const Operator& OperatorGraph::get(const std::string&i)const{auto x=ops_.find(i);if(x==ops_.end())throw std::out_of_range("operator");return x->second;}
std::vector<Operator> OperatorGraph::all()const{std::vector<Operator>v;for(auto&[k,x]:ops_)v.push_back(x);return v;}
std::vector<ExecutionEdge> OperatorGraph::edges()const{return edges_;}
std::vector<std::string> OperatorGraph::topo()const{std::unordered_map<std::string,int>d;for(auto&[k,v]:ops_)d[k]=0;for(auto&e:edges_)d[e.to]++;std::queue<std::string>q;for(auto&[k,v]:d)if(v==0)q.push(k);std::vector<std::string>r;while(!q.empty()){auto n=q.front();q.pop();r.push_back(n);for(auto&e:edges_)if(e.from==n&&--d[e.to]==0)q.push(e.to);}if(r.size()!=ops_.size())throw std::runtime_error("graph cycle");return r;}
}
