// Measuring frame shared by the C++ backends; the protocol is described in ../README.md.
// A backend is a type with
//
//   static constexpr bool has_sums, has_strings;
//   Operand build(const std::vector<Term>&, size_t n_qubits);
//   Result  product(const Operand&, const Operand&);
//   Result  commutator(const Operand&, const Operand&);
//   size_t  count(const Result&);
//   void    terms(const Result&, Terms&);
//   String  string(const std::string& label);
//   Strung  string_product(const String&, const String&);
//   void    string_terms(const Strung&, Terms&);
//
// Only what its flags ask for has to exist.
#pragma once

#include <algorithm>
#include <chrono>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace harness {

constexpr size_t kVerifyMaxTerms = 100;
constexpr double kZeroTol = 1e-14;  // for the backends that ask for a threshold

struct Term {
    std::string label;
    double coeff;
};

struct Point {
    std::string scan;
    size_t n_terms, n_qubits;
    long weight;  // -1 = dense
    double growth;
    std::vector<Term> a, b;
};

/// Result terms, keyed like the JSON: sorted qubits, for example "0X,5Y".
class Terms {
       public:
        void add(std::vector<std::pair<size_t, char>> ops, std::complex<double> value) {
                std::sort(ops.begin(), ops.end());
                std::string key;
                for (const auto& [qubit, pauli] : ops) {
                        if (!key.empty()) key += ',';
                        key += std::to_string(qubit) + pauli;
                }
                map_[key] += value;
        }
        void add_label(const std::string& label, std::complex<double> value) {
                std::vector<std::pair<size_t, char>> ops;
                for (size_t q = 0; q < label.size(); ++q) {
                        if (label[q] != 'I') ops.emplace_back(q, label[q]);
                }
                add(std::move(ops), value);
        }
        std::string json() const {
                std::string out = "{";
                char buffer[96];
                for (const auto& [key, value] : map_) {
                        if (std::abs(value) <= 1e-12) continue;
                        std::snprintf(buffer, sizeof buffer, "[%.17g,%.17g]", value.real(), value.imag());
                        if (out.size() > 1) out += ',';
                        out += '"' + key + "\":" + buffer;
                }
                return out + "}";
        }

       private:
        std::map<std::string, std::complex<double>> map_;
};

template <typename T>
inline void keep(const T& value) {
#if defined(__GNUC__)
        asm volatile("" : : "g"(&value) : "memory");
#else
        static const void* volatile sink;
        sink = &value;
#endif
}

inline int fixed_repeats() {
    const char* s = std::getenv("PE_BENCH_REPEATS");
    return s ? std::max(1, std::atoi(s)) : 0;
}
inline void journal(double sample = -1, size_t batch = 1) {
    const char* path = std::getenv("PE_BENCH_SAMPLE_JOURNAL");
    if (!path) return;
    std::ofstream f(path, std::ios::app);
    if (sample < 0) f << "{\"kind\":\"start\"}\n";
    else { char b[128]; std::snprintf(b, sizeof b, "{\"kind\":\"sample\",\"time_s\":%.17g,\"batch_size\":%zu}\n", sample, batch); f << b; }
}
using clock = std::chrono::steady_clock;

inline double seconds_since(clock::time_point start) {
        return std::chrono::duration<double>(clock::now() - start).count();
}

inline double median(std::vector<double> values) {
        std::sort(values.begin(), values.end());
        const size_t n = values.size();
        return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

inline std::string escape(const std::string& text) {
        std::string out;
        for (char c : text) {
                if (c == '"' || c == '\\') out += '\\';
                out += (c == '\n' || c == '\r') ? ' ' : c;
        }
        return out;
}

class Session {
       public:
        /// argv: manifest, output file, budget in seconds, longest predicted call in seconds.
        Session(int argc, char** argv) {
                if (argc != 5) {
                        std::fprintf(stderr, "usage: %s <manifest> <out> <budget> <max-call>\n", argv[0]);
                        std::exit(2);
                }
                out_.open(argv[2], std::ios::app);
                budget_ = std::atof(argv[3]);
                max_call_ = std::atof(argv[4]);
                const char* threads = std::getenv("OMP_NUM_THREADS");
                threads_ = threads ? std::atoi(threads) : 1;

                std::ifstream manifest(argv[1]);
                std::string scan, file;
                size_t n_terms, n_qubits;
                long weight;
                double growth;
                while (manifest >> scan >> n_terms >> n_qubits >> weight >> growth >> file) {
                        Point p{scan, n_terms, n_qubits, weight, growth, {}, {}};
                        std::ifstream data(file);
                        size_t n_a, n_b;
                        data >> n_a >> n_b;
                        p.a.resize(n_a);
                        p.b.resize(n_b);
                        for (auto& t : p.a) data >> t.label >> t.coeff;
                        for (auto& t : p.b) data >> t.label >> t.coeff;
                        points.push_back(std::move(p));
                }
        }

        std::vector<Point> points;

        void meta(const std::string& version, const std::string& string_type, const std::string& notes = "") {
                emit("{\"kind\":\"meta\",\"version\":\"" + escape(version) + "\",\"string_type\":\"" + escape(string_type) +
                     "\",\"notes\":\"" + escape(notes) + "\"}");
        }

        /// Measures every operation of the point that the backend has and that is not stopped.
        template <typename B>
        void run(const Point& p) {
                if (p.scan == "string") {
                        if constexpr (B::has_strings) run_string<B>(p);
                        return;
                }
                if constexpr (B::has_sums) {
                        auto a = B::build(p.a, p.n_qubits);
                        auto b = B::build(p.b, p.n_qubits);
                        run_op<B>(p, "product", [&] { return B::product(a, b); });
                        run_op<B>(p, "commutator", [&] { return B::commutator(a, b); });
                }
        }

        void thread_observation(size_t count) {
                emit("{\"kind\":\"thread_observation\",\"os_threads_at_finish\":" + std::to_string(count) + "}");
        }

       private:
        void emit(const std::string& line) {
                out_ << line << '\n';
                out_.flush();
        }

        std::string base(const Point& p, const std::string& op) const {
                return "\"scan\":\"" + p.scan + "\",\"op\":\"" + op + "\",\"n_terms\":" + std::to_string(p.n_terms) +
                       ",\"n_qubits\":" + std::to_string(p.n_qubits) + ",\"weight\":" +
                       (p.weight < 0 ? std::string("null") : std::to_string(p.weight));
        }

        static std::string samples_json(const std::vector<double>& samples) {
                std::string out = "[";
                char buffer[40];
                for (size_t i = 0; i < samples.size(); ++i) {
                        std::snprintf(buffer, sizeof buffer, "%s%.9e", i ? "," : "", samples[i]);
                        out += buffer;
                }
                return out + "]";
        }

        /// Raw samples within about the budget. A call slower than the budget gives its one
        /// sample. Each sample includes freeing the result, but not counting its terms.
        template <typename F>
        std::vector<double> measure(F&& call, size_t& result_terms, const std::function<size_t(const decltype(call())&)>& count) {
                journal();
                auto start = clock::now();
                double one;
                {
                        auto first = call();
                        one = seconds_since(start);
                        result_terms = count(first);
                        start = clock::now();
                }
                one += seconds_since(start);
                if (!fixed_repeats() && one > budget_) return {one};
                const double most = one < 1e-3 ? 101.0 : 15.0;  // short calls are noisier
                const int repeats = fixed_repeats() ? fixed_repeats() : static_cast<int>(std::min(most, std::max(3.0, budget_ / std::max(one, 1e-9))));
                if (one < 0.05) {
                        auto warm = call();
                        keep(warm);
                }
                std::vector<double> samples;
                for (int i = 0; i < repeats; ++i) {
                        start = clock::now();
                        {
                                auto r = call();
                                keep(r);
                        }
                        samples.push_back(seconds_since(start));
                        journal(samples.back());
                }
                return samples;
        }

        template <typename B, typename F>
        void run_op(const Point& p, const std::string& op, F&& call) {
                const char* selected = std::getenv("PE_BENCH_OP");
                if (selected && op != selected) return;
                const std::string key = p.scan + "/" + op;
                if (stopped_.count(key)) return;
                try {
                        size_t result_terms = 0;
                        const auto samples = measure(call, result_terms, [](const decltype(call())& r) { return B::count(r); });
                        emit("{\"kind\":\"time\"," + base(p, op) + ",\"times_s\":" + samples_json(samples) +
                             ",\"result_terms\":" + std::to_string(result_terms) + "}");
                        const double m = median(samples);
                        std::printf("[t=%d] %-10s %-12s terms=%5zu qubits=%5zu %12.3f ms (%zux)\n", threads_, op.c_str(), p.scan.c_str(),
                                    p.n_terms, p.n_qubits, m * 1e3, samples.size());
                        std::fflush(stdout);
                        if (m * p.growth > max_call_) {
                                stopped_.insert(key);
                                emit("{\"kind\":\"stopped\",\"scan\":\"" + p.scan + "\",\"op\":\"" + op + "\",\"after\":" +
                                     std::to_string(p.scan.rfind("qubits", 0) == 0 ? p.n_qubits : p.n_terms) + "}");
                        }
                        if ((threads_ == 1 || std::getenv("PE_BENCH_VERIFY")) && p.n_terms <= (std::getenv("PE_BENCH_VERIFY_MAX_TERMS") ? static_cast<size_t>(std::atoi(std::getenv("PE_BENCH_VERIFY_MAX_TERMS"))) : kVerifyMaxTerms)) {
                                Terms terms;
                                B::terms(call(), terms);
                                emit("{\"kind\":\"verify\"," + base(p, op) + ",\"terms\":" + terms.json() + "}");
                        }
                } catch (const std::exception& e) {
                        stopped_.insert(key);
                        emit("{\"kind\":\"error\",\"where\":{" + base(p, op) + "},\"message\":\"" + escape(e.what()) + "\"}");
                }
        }

        template <typename B>
        void run_string(const Point& p) {
                try {
                        const auto a = B::string(p.a[0].label);
                        const auto b = B::string(p.b[0].label);
                        size_t batch = 1;
                        for (;;) {
                                const auto start = clock::now();
                                for (size_t i = 0; i < batch; ++i) {
                                        keep(a);  // no moving the product out of the loop
                                        keep(b);
                                        auto r = B::string_product(a, b);
                                        keep(r);
                                }
                                if (seconds_since(start) > 1e-3 || batch > (1u << 24)) break;
                                batch *= 4;
                        }
                        const int repeats = fixed_repeats() ? fixed_repeats() : 15;
                        journal();
                        std::vector<double> samples;
                        for (int s = 0; s < repeats; ++s) {
                                const auto start = clock::now();
                                for (size_t i = 0; i < batch; ++i) {
                                        keep(a);
                                        keep(b);
                                        auto r = B::string_product(a, b);
                                        keep(r);
                                }
                                samples.push_back(seconds_since(start) / static_cast<double>(batch));
                                journal(samples.back(), batch);
                        }
                        emit("{\"kind\":\"time\"," + base(p, "string") + ",\"times_s\":" + samples_json(samples) + ",\"result_terms\":1}");
                        std::printf("[t=%d] string %5zu qubits %12.1f ns\n", threads_, p.n_qubits, median(samples) * 1e9);
                        std::fflush(stdout);
                        if (threads_ == 1 || std::getenv("PE_BENCH_VERIFY")) {
                                Terms terms;
                                B::string_terms(B::string_product(a, b), terms);
                                emit("{\"kind\":\"verify\"," + base(p, "string") + ",\"terms\":" + terms.json() + "}");
                        }
                } catch (const std::exception& e) {
                        emit("{\"kind\":\"error\",\"where\":{" + base(p, "string") + "},\"message\":\"" + escape(e.what()) + "\"}");
                }
        }

        std::ofstream out_;
        double budget_ = 2.0, max_call_ = 60.0;
        int threads_ = 1;
        std::set<std::string> stopped_;
};

}  // namespace harness
