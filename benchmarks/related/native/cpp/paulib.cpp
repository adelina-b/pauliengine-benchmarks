// PauLIB through its C++ headers. A template instance is chosen per 64-bit word count,
// as its Python bindings do. Its sums have real coefficients, with a phase per string.
#include <PauliString.h>
#include <PauliSum.h>

#include "harness.h"

namespace {

std::pair<std::complex<double>, std::string> split_phase(std::string label) {
        std::complex<double> phase = 1.0;
        size_t i = 0;
        if (i < label.size() && (label[i] == '+' || label[i] == '-')) {
                if (label[i] == '-') phase = -1.0;
                ++i;
        }
        if (i < label.size() && label[i] == 'i') {
                phase *= std::complex<double>(0.0, 1.0);
                ++i;
        }
        return {phase, label.substr(i)};
}

template <std::size_t N>
struct Backend {
        static constexpr bool has_sums = true, has_strings = true;
        using Sum = paulib::PauliSum<N, double>;
        using String = paulib::PauliString<N>;

        static Sum build(const std::vector<harness::Term>& ts, size_t) {
                std::vector<std::pair<std::string, double>> terms;
                terms.reserve(ts.size());
                for (const auto& t : ts) terms.emplace_back(t.label, t.coeff);
                Sum s(terms);
                s.canonicalize();
                return s;
        }
        static Sum product(const Sum& a, const Sum& b) {
                Sum r = a * b;
                r.canonicalize();
                return r;
        }
        static Sum commutator(const Sum& a, const Sum& b) {
                Sum r = paulib::commutator(a, b);
                r.canonicalize();
                return r;
        }
        static size_t count(const Sum& r) { return r.get_length(); }
        static void terms(const Sum& r, harness::Terms& out) {
                for (std::size_t i = 0; i < r.get_length(); ++i) {
                        const auto [phase, label] = split_phase(r.get_pauli_string(i).to_string());
                        out.add_label(label, phase * r.value[i]);
                }
        }
        static String string(const std::string& label) { return String(label); }
        static String string_product(const String& a, const String& b) { return a * b; }
        static void string_terms(const String& r, harness::Terms& out) {
                const auto [phase, label] = split_phase(r.to_string());
                out.add_label(label, phase);
        }
};

template <std::size_t N, std::size_t... Rest>
void dispatch(harness::Session& session, const harness::Point& p) {
        if (p.n_qubits <= N) {
                session.run<Backend<N>>(p);
        } else if constexpr (sizeof...(Rest) > 0) {
                dispatch<Rest...>(session, p);
        }
}

}  // namespace

int main(int argc, char** argv) {
        harness::Session session(argc, argv);
        session.meta(PAULIB_COMMIT_TEXT, "PauliString", "stores real and imaginary part as separate entries");
        for (const auto& p : session.points) dispatch<64, 128, 256, 512, 1024>(session, p);
}
