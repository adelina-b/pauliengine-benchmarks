// fastfermion through its C++ headers; the qubit limit is a compile-time constant.
#include <pauli_algebra.h>

#include "harness.h"

using namespace fastfermion;

namespace {

using Pair = std::pair<int, char>;

std::vector<Pair> sparse(const std::string& label) {
        std::vector<Pair> ops;
        for (size_t q = 0; q < label.size(); ++q) {
                if (label[q] != 'I') ops.emplace_back(static_cast<int>(q), label[q]);
        }
        return ops;
}

void add_string(const PauliString& s, std::complex<double> value, harness::Terms& out) {
        std::vector<std::pair<size_t, char>> ops;
        for (const auto& [qubit, pauli] : s.indices()) ops.emplace_back(static_cast<size_t>(qubit), pauli);
        out.add(std::move(ops), value);
}

struct Backend {
        static constexpr bool has_sums = true, has_strings = true;

        static PauliPolynomial build(const std::vector<harness::Term>& ts, size_t) {
                PauliPolynomial out;
                for (const auto& t : ts) out += PauliPolynomial(sparse(t.label), ff_complex(t.coeff, 0.0));
                return out;
        }
        static PauliPolynomial product(const PauliPolynomial& a, const PauliPolynomial& b) {
                return (a * b).compress(harness::kZeroTol);
        }
        static PauliPolynomial commutator(const PauliPolynomial& a, const PauliPolynomial& b) {
                return a.commutator(b).compress(harness::kZeroTol);
        }
        static size_t count(const PauliPolynomial& r) { return r.terms.size(); }
        static void terms(const PauliPolynomial& r, harness::Terms& out) {
                for (const auto& [s, c] : r.terms) add_string(s, c, out);
        }
        static PauliString string(const std::string& label) { return PauliString(sparse(label)); }
        static PauliMonomial string_product(const PauliString& a, const PauliString& b) { return a * b; }
        static void string_terms(const PauliMonomial& r, harness::Terms& out) { add_string(r.s, r.coeff, out); }
};

}  // namespace

int main(int argc, char** argv) {
        harness::Session session(argc, argv);
        session.meta(FASTFERMION_COMMIT_TEXT, "PauliString");
        for (const auto& p : session.points) {
                if (p.n_qubits <= static_cast<size_t>(ff_ulong::DIGITS)) session.run<Backend>(p);
        }
}
