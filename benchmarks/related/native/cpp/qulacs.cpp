// Qulacs through cppsim. It has no commutator and no function to drop cancelled terms.
#include <cppsim/general_quantum_operator.hpp>
#include <cppsim/pauli_operator.hpp>

#include "harness.h"

namespace {

using Op = GeneralQuantumOperator;

std::string sparse_text(const std::string& label) {
        std::string out;
        for (size_t q = 0; q < label.size(); ++q) {
                if (label[q] != 'I') {
                        out += label[q];
                        out += ' ';
                        out += std::to_string(q);
                        out += ' ';
                }
        }
        return out;
}

void add_term(const PauliOperator& t, harness::Terms& out) {
        const auto indices = t.get_index_list();
        const auto ids = t.get_pauli_id_list();
        std::vector<std::pair<size_t, char>> ops;
        for (size_t i = 0; i < indices.size(); ++i) ops.emplace_back(indices[i], "IXYZ"[ids[i]]);
        out.add(std::move(ops), t.get_coef());
}

struct Backend {
        static constexpr bool has_sums = true, has_strings = true;

        static Op build(const std::vector<harness::Term>& ts, size_t n_qubits) {
                Op op(static_cast<UINT>(n_qubits));
                for (const auto& t : ts) op.add_operator(std::complex<double>(t.coeff, 0.0), sparse_text(t.label));
                return op;
        }
        static Op product(const Op& a, const Op& b) { return a * b; }
        static Op commutator(const Op& a, const Op& b) { return a * b - b * a; }
        static size_t count(const Op& r) { return r.get_term_count(); }
        static void terms(const Op& r, harness::Terms& out) {
                for (UINT i = 0; i < r.get_term_count(); ++i) add_term(*r.get_term(i), out);
        }
        static PauliOperator string(const std::string& label) { return PauliOperator(sparse_text(label), 1.0); }
        static PauliOperator string_product(const PauliOperator& a, const PauliOperator& b) { return a * b; }
        static void string_terms(const PauliOperator& r, harness::Terms& out) { add_term(r, out); }
};

}  // namespace

int main(int argc, char** argv) {
        harness::Session session(argc, argv);
        session.meta(QULACS_COMMIT_TEXT, "PauliOperator", "commutator keeps terms that cancelled, as zeros");
        for (const auto& p : session.points) session.run<Backend>(p);
}
