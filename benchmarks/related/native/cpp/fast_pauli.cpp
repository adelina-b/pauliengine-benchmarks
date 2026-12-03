// fast-pauli through its C++ headers. It is built for applying operators to states:
// the product merges per thread only, and there is neither a commutator nor a merge of
// two operators, so the commutator is a * b followed by -(b * a) appended without merging.
#include <fast_pauli.hpp>

#include "harness.h"

namespace {

using Op = fast_pauli::PauliOp<double, std::complex<double>>;
using String = fast_pauli::PauliString;

void add_string(const String& s, std::complex<double> value, harness::Terms& out) {
        std::string label;
        for (const auto& pauli : s.paulis) label += "IXYZ"[pauli.code];
        out.add_label(label, value);
}

struct Backend {
        static constexpr bool has_sums = true, has_strings = true;

        static Op build(const std::vector<harness::Term>& ts, size_t) {
                std::vector<std::complex<double>> coeffs;
                std::vector<String> strings;
                for (const auto& t : ts) {
                        coeffs.emplace_back(t.coeff, 0.0);
                        strings.emplace_back(t.label);
                }
                return Op(std::move(coeffs), std::move(strings));
        }
        static Op product(const Op& a, const Op& b) { return a * b; }
        static Op commutator(const Op& a, const Op& b) {
                Op r = a * b;
                Op other = b * a;
                other.scale(std::complex<double>(-1.0, 0.0));
                r.extend(other);
                return r;
        }
        static size_t count(const Op& r) { return r.n_pauli_strings(); }
        static void terms(const Op& r, harness::Terms& out) {
                for (size_t i = 0; i < r.n_pauli_strings(); ++i) add_string(r.pauli_strings[i], r.coeffs[i], out);
        }
        static String string(const std::string& label) { return String(label); }
        static std::pair<std::complex<double>, String> string_product(const String& a, const String& b) { return a * b; }
        static void string_terms(const std::pair<std::complex<double>, String>& r, harness::Terms& out) {
                add_string(r.second, r.first, out);
        }
};

}  // namespace

int main(int argc, char** argv) {
        harness::Session session(argc, argv);
        session.meta(FAST_PAULI_COMMIT_TEXT, "PauliString",
                     "with several threads the product keeps duplicates; the commutator keeps duplicates and zeros");
        for (const auto& p : session.points) session.run<Backend>(p);
}
