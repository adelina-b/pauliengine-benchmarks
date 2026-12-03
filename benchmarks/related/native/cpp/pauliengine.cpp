// PauliEngine through its C++ headers, complex coefficients.
#include <pauliengine/QubitHamiltonian.h>

#include "harness.h"
#include <filesystem>

namespace {

using Coeff = std::complex<double>;
using String = PauliString<Coeff>;
using Sum = QubitHamiltonian<Coeff>;

void add_ops(const String& s, harness::Terms& terms) {
        std::vector<std::pair<size_t, char>> ops;
        for (const auto& [qubit, pauli] : s.to_dictionary().second) {
                ops.emplace_back(static_cast<size_t>(qubit), pauli[0]);
        }
        terms.add(std::move(ops), s.coeff);
}

struct Backend {
        static constexpr bool has_sums = true, has_strings = true;

        static Sum build(const std::vector<harness::Term>& ts, size_t) {
                std::vector<String> strings;
                strings.reserve(ts.size());
                for (const auto& t : ts) {
                        Coeff coeff(t.coeff, 0.0);
                        strings.emplace_back(coeff, t.label);
                }
                return Sum(std::move(strings));
        }
        static Sum product(const Sum& a, const Sum& b) { return a * b; }
        static Sum commutator(const Sum& a, const Sum& b) { return a.commutator(b); }
        static size_t count(const Sum& r) { return r.size(); }
        static void terms(const Sum& r, harness::Terms& out) {
                for (const auto& s : r.terms()) add_ops(s, out);
        }
        static String string(const std::string& label) {
                Coeff one(1.0, 0.0);
                return String(one, label);
        }
        static String string_product(const String& a, const String& b) { return a * b; }
        static void string_terms(const String& r, harness::Terms& out) { add_ops(r, out); }
};

}  // namespace

int main(int argc, char** argv) {
        harness::Session session(argc, argv);
        session.meta(PAULIENGINE_VERSION_TEXT, "PauliString");
        for (const auto& p : session.points) session.run<Backend>(p);
        size_t observed = 0;
        if (std::filesystem::exists("/proc/self/task"))
                for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task")) { (void)entry; ++observed; }
        session.thread_observation(observed);
}
