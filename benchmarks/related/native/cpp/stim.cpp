// Stim has no sums of strings, only single strings with a phase of 1 or +-i. Sums are
// emulated here as two arrays, Stim strings and complex coefficients: Stim forms every
// product, and this file merges equal strings by sorting them. The merge is not part
// of Stim, so the sum timings measure Stim's string product plus this emulation.
#include <stim.h>

#include <numeric>

#include "harness.h"

namespace {

constexpr size_t W = stim::MAX_BITWORD_WIDTH;
using String = stim::PauliString<W>;
using Complex = std::complex<double>;

const Complex kPowersOfI[4] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};

struct Product {
        String string;
        uint8_t log_i;
};

// Every string has sign +1; its phase is part of the coefficient.
struct Sum {
        std::vector<String> strings;
        std::vector<Complex> coeffs;
};

bool words_less(const String& a, const String& b) {
        const size_t n = a.xs.num_u64_padded();
        for (size_t w = 0; w < n; ++w) {
                if (a.xs.u64[w] != b.xs.u64[w]) return a.xs.u64[w] < b.xs.u64[w];
        }
        for (size_t w = 0; w < n; ++w) {
                if (a.zs.u64[w] != b.zs.u64[w]) return a.zs.u64[w] < b.zs.u64[w];
        }
        return false;
}

bool words_equal(const String& a, const String& b) { return a.xs == b.xs && a.zs == b.zs; }

// Sorts the terms by operator, adds the coefficients of equal operators and drops zeros.
Sum merge(Sum terms) {
        std::vector<size_t> order(terms.strings.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::sort(order.begin(), order.end(),
                  [&](size_t i, size_t j) { return words_less(terms.strings[i], terms.strings[j]); });
        Sum out;
        for (size_t k = 0; k < order.size();) {
                Complex c = terms.coeffs[order[k]];
                size_t next = k + 1;
                while (next < order.size() && words_equal(terms.strings[order[k]], terms.strings[order[next]])) {
                        c += terms.coeffs[order[next++]];
                }
                if (c != Complex(0.0, 0.0)) {
                        out.strings.push_back(std::move(terms.strings[order[k]]));
                        out.coeffs.push_back(c);
                }
                k = next;
        }
        return out;
}

Sum combine(const Sum& a, const Sum& b, bool commutator) {
        Sum terms;
        for (size_t i = 0; i < a.strings.size(); ++i) {
                for (size_t j = 0; j < b.strings.size(); ++j) {
                        if (commutator && a.strings[i].ref().commutes(b.strings[j].ref())) continue;
                        String p = a.strings[i];
                        const uint8_t log_i = p.ref().inplace_right_mul_returning_log_i_scalar(b.strings[j].ref());
                        terms.coeffs.push_back(a.coeffs[i] * b.coeffs[j] * kPowersOfI[log_i & 3] * (commutator ? 2.0 : 1.0));
                        terms.strings.push_back(std::move(p));
                }
        }
        return merge(std::move(terms));
}

std::string label_of(const String& s) {
        std::string label;
        for (size_t q = 0; q < s.num_qubits; ++q) label += "IXYZ"[s.py_get_item(static_cast<int64_t>(q))];
        return label;
}

struct Backend {
        static constexpr bool has_sums = true, has_strings = true;

        static Sum build(const std::vector<harness::Term>& ts, size_t) {
                Sum s;
                for (const auto& t : ts) {
                        s.strings.push_back(String::from_str(t.label));
                        s.coeffs.emplace_back(t.coeff, 0.0);
                }
                return s;
        }
        static Sum product(const Sum& a, const Sum& b) { return combine(a, b, false); }
        static Sum commutator(const Sum& a, const Sum& b) { return combine(a, b, true); }
        static size_t count(const Sum& r) { return r.strings.size(); }
        static void terms(const Sum& r, harness::Terms& out) {
                for (size_t k = 0; k < r.strings.size(); ++k) out.add_label(label_of(r.strings[k]), r.coeffs[k]);
        }

        static String string(const std::string& label) { return String::from_str(label); }
        static Product string_product(const String& a, const String& b) {
                Product r{a, 0};
                r.log_i = r.string.ref().inplace_right_mul_returning_log_i_scalar(b.ref());
                return r;
        }
        static void string_terms(const Product& r, harness::Terms& out) {
                out.add_label(label_of(r.string), kPowersOfI[r.log_i & 3]);
        }
};

}  // namespace

int main(int argc, char** argv) {
        harness::Session session(argc, argv);
        session.meta(STIM_COMMIT_TEXT, "PauliString",
                     "sums emulated: an array of Stim strings and an array of coefficients; Stim forms every "
                     "product, equal strings are merged by sorting in the benchmark, not in Stim");
        for (const auto& p : session.points) session.run<Backend>(p);
}
