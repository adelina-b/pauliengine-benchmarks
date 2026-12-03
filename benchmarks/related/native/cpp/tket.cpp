// tket's C++ core has single Pauli tensors only; the sums of pytket are written in Python.
// This uses the dense form with complex coefficients, the faster of its two containers.
// Sums are emulated here as an array of tensors, each carrying its coefficient: tket forms
// every product, and this file merges equal strings by sorting them, which is not part of
// tket. The sum timings therefore measure tket's tensor product plus this emulation.
#include <tket/Utils/PauliTensor.hpp>

#include <numeric>

#include "harness.h"

namespace {

using Tensor = tket::CxPauliTensor;
using Sum = std::vector<Tensor>;

Tensor make(const std::string& label, std::complex<double> coeff) {
        tket::DensePauliMap paulis;
        paulis.reserve(label.size());
        for (char c : label) {
                paulis.push_back(c == 'X' ? tket::Pauli::X : c == 'Y' ? tket::Pauli::Y : c == 'Z' ? tket::Pauli::Z : tket::Pauli::I);
        }
        return Tensor(paulis, coeff);
}

// Sorts the tensors by string, adds the coefficients of equal strings and drops zeros.
Sum merge(Sum terms) {
        std::vector<size_t> order(terms.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::sort(order.begin(), order.end(), [&](size_t i, size_t j) { return terms[i].string < terms[j].string; });
        Sum out;
        for (size_t k = 0; k < order.size();) {
                std::complex<double> c = terms[order[k]].coeff;
                size_t next = k + 1;
                while (next < order.size() && terms[order[next]].string == terms[order[k]].string) {
                        c += terms[order[next++]].coeff;
                }
                if (c != std::complex<double>(0.0, 0.0)) {
                        Tensor t = std::move(terms[order[k]]);
                        t.coeff = c;
                        out.push_back(std::move(t));
                }
                k = next;
        }
        return out;
}

Sum combine(const Sum& a, const Sum& b, bool commutator) {
        Sum terms;
        for (const auto& ta : a) {
                for (const auto& tb : b) {
                        if (commutator && ta.commutes_with(tb)) continue;
                        Tensor p = ta * tb;
                        if (commutator) p.coeff *= 2.0;
                        terms.push_back(std::move(p));
                }
        }
        return merge(std::move(terms));
}

void add_tensor(const Tensor& r, harness::Terms& out) {
        std::vector<std::pair<size_t, char>> ops;
        for (size_t q = 0; q < r.string.size(); ++q) {
                if (r.string[q] != tket::Pauli::I) ops.emplace_back(q, "IXYZ"[static_cast<int>(r.string[q])]);
        }
        out.add(std::move(ops), r.coeff);
}

struct Backend {
        static constexpr bool has_sums = true, has_strings = true;

        static Sum build(const std::vector<harness::Term>& ts, size_t) {
                Sum s;
                s.reserve(ts.size());
                for (const auto& t : ts) s.push_back(make(t.label, std::complex<double>(t.coeff, 0.0)));
                return s;
        }
        static Sum product(const Sum& a, const Sum& b) { return combine(a, b, false); }
        static Sum commutator(const Sum& a, const Sum& b) { return combine(a, b, true); }
        static size_t count(const Sum& r) { return r.size(); }
        static void terms(const Sum& r, harness::Terms& out) {
                for (const auto& t : r) add_tensor(t, out);
        }

        static Tensor string(const std::string& label) { return make(label, std::complex<double>(1.0, 0.0)); }
        static Tensor string_product(const Tensor& a, const Tensor& b) { return a * b; }
        static void string_terms(const Tensor& r, harness::Terms& out) { add_tensor(r, out); }
};

}  // namespace

int main(int argc, char** argv) {
        harness::Session session(argc, argv);
        session.meta(TKET_COMMIT_TEXT, "CxPauliTensor",
                     "sums emulated: an array of tket tensors, merged by sorting in the benchmark, not in tket");
        for (const auto& p : session.points) session.run<Backend>(p);
}
