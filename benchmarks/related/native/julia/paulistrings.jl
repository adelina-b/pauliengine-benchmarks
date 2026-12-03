# PauliStrings.jl, complex coefficients. Its strings keep Y as X times Z, so the coefficient
# holds the factor i per Y. A string has its own product, which returns the sign separately.
include("harness.jl")
using .Harness
using PauliStrings

function build(ts, n_qubits)
    P = paulistringtype(n_qubits)
    strings = [P(replace(label, 'I' => '1')) for (label, _) in ts]
    coeffs = [ComplexF64(c * (1.0im)^ycount(s)) for ((_, c), s) in zip(ts, strings)]
    Operator{P,ComplexF64}(strings, coeffs)
end

function add_string!(out, s, c, n_qubits)
    label, phase = vw_to_string(s.v, s.w, n_qubits)
    ops = [(q - 1, ch) for (q, ch) in enumerate(label) if ch != '1']
    add_term!(out, ops, c / phase)
end

function main()
    session = Session(ARGS)
    emit_meta(session, string(pkgversion(PauliStrings)), "PauliString")
    for p in session.points
        n = p.n_qubits
        run_sums(session, p, build, (a, b) -> a * b, (a, b) -> commutator(a, b), length,
                 (r, out) -> foreach((s, c) -> add_string!(out, s, c, n), r.strings, r.coeffs))
        run_string(session, p,
                   label -> (s = paulistringtype(n)(replace(label, 'I' => '1')); (s, ComplexF64((1.0im)^ycount(s)))),
                   ((s1, c1), (s2, c2)) -> ((s, k) = PauliStrings.prod(s1, s2); (s, c1 * c2 * k)),
                   ((s, c), out) -> add_string!(out, s, c, n))
    end
end

main()
