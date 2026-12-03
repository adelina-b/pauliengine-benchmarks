// Benchmark-only public-API dispatcher matching the frozen Python mean-weight rule.
// No arithmetic kernel changes; setup is outside timing, dispatch/conversion inside.
#include <pauliengine/SparsePauliStringSum.h>
#include "harness.h"
#include <variant>
#include <bit>
#include <filesystem>
using C=std::complex<double>;
using PS=PauliString<C>;
using Dense=QubitHamiltonian<C>;
using Sparse=SparsePauliStringSum<C>;
using Sum=std::variant<Dense,Sparse>;
struct Extent { double span=0,mean=0; };
Extent extent(const Sum& h) {
 if(h.index()==1) {const auto& s=std::get<Sparse>(h);return {double(s.span()),s.size()?double(s.terms().sites.size())/double(s.size()):0.};}
 const auto& rows=std::get<Dense>(h).term_storage();Extent e;size_t weight=0;
 for(size_t i=0;i<rows.size();++i)for(size_t k=0;k<rows.width();++k) {
  const uint64_t bits=rows.x(i)[k]|rows.y(i)[k];weight+=size_t(std::popcount(bits));
  if(bits)e.span=std::max(e.span,double(k*64+64-std::countl_zero(bits)));
 }
 e.mean=rows.size()?double(weight)/double(rows.size()):0.;return e;
}
Dense dense(const Sum& x){return x.index()==0?std::get<Dense>(x):std::get<Sparse>(x).to_dense();}
Sparse sparse(const Sum& x){return x.index()==1?std::get<Sparse>(x):Sparse(std::get<Dense>(x));}
const char* kind(const Sum& h){return h.index()==1?"SparsePauliStringSumComplex":"PauliStringSumComplex";}
struct Backend {
 static constexpr bool has_sums=true,has_strings=false;
 static Sum build(const std::vector<harness::Term>& ts,size_t) {
  std::vector<PS> words;double span=0,weight=0;words.reserve(ts.size());
  for(const auto& t:ts){C coefficient(t.coeff,0);words.emplace_back(coefficient,t.label);for(size_t q=0;q<t.label.size();++q)if(t.label[q]!='I'){++weight;span=std::max(span,double(q+1));}}
  if(pauliengine_detail::sparse_enters(span,ts.empty()?0:weight/double(ts.size())))return Sparse(words);
  return Dense(std::move(words));
 }
 static Sum finish(Sparse x){if(x.fits_sparse())return x;return x.to_dense();}
 static Sum op(const Sum& a,const Sum& b,bool comm) {
  if(a.index()==0&&b.index()==0){const auto& x=std::get<Dense>(a);const auto& y=std::get<Dense>(b);return comm?x.commutator(y):x*y;}
  const auto ea=extent(a),eb=extent(b);const double span=std::max(ea.span,eb.span);
  if(pauliengine_detail::sparse_stays(span,std::min(ea.mean+eb.mean,span))) {
   // Use existing sparse operands by reference; convert only a dense operand.
   if(a.index()==1&&b.index()==1){const auto& x=std::get<Sparse>(a);const auto& y=std::get<Sparse>(b);return finish(comm?x.commutator(y):x*y);}
   if(a.index()==0){auto x=Sparse(std::get<Dense>(a));const auto& y=std::get<Sparse>(b);return finish(comm?x.commutator(y):x*y);}
   const auto& x=std::get<Sparse>(a);auto y=Sparse(std::get<Dense>(b));return finish(comm?x.commutator(y):x*y);
  }
  if(a.index()==1&&b.index()==1){auto x=std::get<Sparse>(a).to_dense(),y=std::get<Sparse>(b).to_dense();return comm?x.commutator(y):x*y;}
  if(a.index()==1){auto x=std::get<Sparse>(a).to_dense();const auto& y=std::get<Dense>(b);return comm?x.commutator(y):x*y;}
  const auto& x=std::get<Dense>(a);auto y=std::get<Sparse>(b).to_dense();return comm?x.commutator(y):x*y;
 }
 static Sum product(const Sum&a,const Sum&b){return op(a,b,false);}
 static Sum commutator(const Sum&a,const Sum&b){return op(a,b,true);}
 static size_t count(const Sum&h){return std::visit([](const auto& x){return x.size();},h);}
 static void terms(const Sum&h,harness::Terms&out){
  if(h.index()==0){for(const auto&s:std::get<Dense>(h).terms()){std::vector<std::pair<size_t,char>> ops;for(const auto&[q,p]:s.to_dictionary().second)ops.emplace_back(size_t(q),p[0]);out.add(std::move(ops),s.coeff);}}
  else {for(const auto& s:std::get<Sparse>(h).paulistrings()){std::vector<std::pair<size_t,char>> ops;for(const auto&[q,p]:s.to_dictionary().second)ops.emplace_back(size_t(q),p[0]);out.add(std::move(ops),s.coeff);}}
 }
 static C contains(const Sum& h,const std::string&w){C one(1);PS p(one,w);if(h.index()==0)return std::get<Dense>(h).contains(p);return std::get<Sparse>(h).contains(SparsePauliString<C>(p));}
};
int main(int argc,char**argv){
 harness::Session session(argc,argv);session.meta(PAULIENGINE_VERSION_TEXT,"PauliString","Adaptive mean-weight sparse/dense C++ wrapper; public default rule; dispatch and conversions timed");
 for(const auto&p:session.points){session.run<Backend>(p);auto a=Backend::build(p.a,p.n_qubits),b=Backend::build(p.b,p.n_qubits);auto r=Backend::product(a,b);
  harness::Terms probes;if(const char* path=std::getenv("PE_BENCH_PROBES_FILE")){std::ifstream f(path);std::string w;while(f>>w)probes.add_label(w,Backend::contains(r,w));}
  std::ofstream out(argv[2],std::ios::app);out<<"{\"kind\":\"adaptive_evidence\",\"operand_types\":[\""<<kind(a)<<"\",\""<<kind(b)<<"\"],\"result_type\":\""<<kind(r)<<"\",\"probe_terms\":"<<probes.json()<<"}\n";
 }
 size_t threads=0;for(const auto&e:std::filesystem::directory_iterator("/proc/self/task")){(void)e;++threads;}session.thread_observation(threads);
}
