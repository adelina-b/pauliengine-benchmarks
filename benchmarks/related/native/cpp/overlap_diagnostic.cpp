// Same timing frame as the ordinary native benchmark. All probes/dumps are untimed.
#include <pauliengine/QubitHamiltonian.h>
#if PE_DIAGNOSTIC_AFTER
#include <pauliengine/detail/OverlappingPairs.h>
#endif
#include "harness.h"
#include <bit>
#include <cstdint>
#include <cstring>
#include <optional>
#include <filesystem>
#include <unordered_map>

namespace {
using String=PauliString<std::complex<double>>;
using Sum=QubitHamiltonian<std::complex<double>>;
using Flat=pauliengine_detail::FlatTerms;
std::optional<Flat> first_input;

void stage(const char* name) {
    if(const char* path=std::getenv("PE_BENCH_SAMPLE_JOURNAL")) {
        std::ofstream out(path,std::ios::app);out<<"{\"kind\":\"stage\",\"stage\":\""<<name<<"\"}\n";
    }
}
Flat flat(const Sum& h) {
    const auto strings=h.terms();size_t width=0;
    for(const auto& s:strings)width=std::max(width,s.x.size());
    Flat out(strings.size(),width);
    for(size_t i=0;i<strings.size();++i)out.set_row(i,pauliengine_detail::view_of(strings[i]));
    return out;
}
void certificate(const Flat& a,const Flat& b) {
    const size_t n1=a.size(),n2=b.size(),w=std::min(a.width(),b.width());
    std::vector<uint64_t> da(64*w),db(64*w);
    auto degrees=[&](const Flat& f,std::vector<uint64_t>& d) {
        for(size_t i=0;i<f.size();++i)for(size_t k=0;k<w;++k) {
            uint64_t mask=f.x(i)[k]|f.y(i)[k];
            while(mask){++d[64*k+std::countr_zero(mask)];mask&=mask-1;}
        }
    };
    degrees(a,da);degrees(b,db);uint64_t incidences=0;
    for(size_t q=0;q<da.size();++q)incidences+=da[q]*db[q];
    const uint64_t pairs=uint64_t(n1)*n2;
    const bool many=pairs>=4096 && pauliengine_detail::PrefixPartitionedProduct::many_anticommute(a,b);
    std::string route=many?"prefix_partitioned":"all_pairs";int64_t listed=-1;
#if PE_DIAGNOSTIC_AFTER
    if(pairs>=4096 && !many) {
        auto index=pauliengine_detail::OverlappingPairs::find(a,b);
        if(index){listed=static_cast<int64_t>(index->size());route="overlap_index";}
    }
#endif
    if(const char* path=std::getenv("PE_RECHECK_CERTIFICATE")) {
        std::ofstream out(path);
        out<<"{\"source_commit\":\""<<PAULIENGINE_VERSION_TEXT<<"\",\"stored_a\":"<<n1
           <<",\"stored_b\":"<<n2<<",\"all_pairs\":"<<pairs<<",\"overlap_incidences\":"<<incidences
           <<",\"width_words\":"<<std::max(a.width(),b.width())<<",\"sampled_many_anticommute\":"<<(many?"true":"false")
           <<",\"index_cost_guard_passes\":"<<(16.0*double(incidences)<double(pairs)?"true":"false")
           <<",\"listed_pairs\":"<<listed<<",\"dispatch\":\""<<route<<"\"}\n";
    }
}
void u32(std::ostream& out,uint32_t n){for(int k=0;k<4;++k)out.put(char((n>>(8*k))&255));}
void u64(std::ostream& out,uint64_t n){for(int k=0;k<8;++k)out.put(char((n>>(8*k))&255));}
void number(std::ostream& out,double d){if(d==0)d=0;uint64_t bits;std::memcpy(&bits,&d,8);u64(out,bits);}
std::string operator_key(const String& s) {
    auto [coefficient,ops]=s.to_dictionary();
    std::vector<std::pair<int,char>> sorted;
    for(const auto& [q,p]:ops)sorted.emplace_back(q,p[0]);
    std::sort(sorted.begin(),sorted.end());std::ostringstream key;
    for(const auto& [q,p]:sorted){u32(key,static_cast<uint32_t>(q));key.put(p);}
    return key.str();
}
void dump(const Sum& h) {
    const char* path=std::getenv("PE_RECHECK_RESULT");if(!path)return;
    stage("validation");
    struct Row {std::string key;std::complex<double> c;};std::vector<Row> rows;
    for(const auto& term:h.terms())rows.push_back({operator_key(term),term.coeff});
    std::sort(rows.begin(),rows.end(),[](const Row& a,const Row& b){return a.key<b.key;});
    std::ofstream out(path,std::ios::binary);out.write("PEVERIFY1",9);u64(out,rows.size());
    for(const auto& row:rows){u32(out,row.key.size());out.write(row.key.data(),row.key.size());number(out,row.c.real());number(out,row.c.imag());}
    out.close();stage("arithmetic");
}
struct Backend {
    static constexpr bool has_sums=true,has_strings=false;
    static Sum build(const std::vector<harness::Term>& terms,size_t) {
        stage("construction");std::vector<String> strings;strings.reserve(terms.size());
        for(const auto& term:terms) {
            std::complex<double> coefficient(term.coeff,0);
            const bool sparse=term.label=="_" || std::any_of(term.label.begin(),term.label.end(),[](char c){return c>='0'&&c<='9';});
            if(!sparse){strings.emplace_back(coefficient,term.label);continue;}
            std::unordered_map<int,std::string> ops;
            if(term.label!="_") {
                std::istringstream in(term.label);std::string token;
                while(std::getline(in,token,','))ops.emplace(std::stoi(token.substr(1)),token.substr(0,1));
            }
            strings.emplace_back(coefficient,ops);
        }
        Sum out(std::move(strings));auto f=flat(out);
        if(!first_input)first_input=std::move(f);
        else{certificate(*first_input,f);first_input.reset();}
        return out;
    }
    static Sum product(const Sum&a,const Sum&b){return a*b;}
    static Sum commutator(const Sum&a,const Sum&b){return a.commutator(b);}
    static size_t count(const Sum&r){dump(r);return r.size();}
    static void terms(const Sum&r,harness::Terms& out) {
        for(const auto& s:r.terms()) {
            std::vector<std::pair<size_t,char>> ops;
            for(const auto& [q,p]:s.to_dictionary().second)ops.emplace_back(q,p[0]);
            out.add(std::move(ops),s.coeff);
        }
    }
};
}
int main(int argc,char** argv) {
    harness::Session session(argc,argv);session.meta(PAULIENGINE_VERSION_TEXT,"PauliString","untimed dispatch certificate and canonical coefficient digest");
    for(const auto& point:session.points) {
        if(std::getenv("PE_RECHECK_PROBE_ONLY")){Backend::build(point.a,point.n_qubits);Backend::build(point.b,point.n_qubits);}
        else session.run<Backend>(point);
    }
    size_t observed=0;
    if(std::filesystem::exists("/proc/self/task"))
        for(const auto& entry:std::filesystem::directory_iterator("/proc/self/task")){(void)entry;++observed;}
    session.thread_observation(observed);
}
