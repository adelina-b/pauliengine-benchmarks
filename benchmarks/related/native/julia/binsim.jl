# BinSim, from a checkout named by BINSIM_ROOT: its Julia types and multiply() for sums of
# Pauli strings. Its C++ libraries serve the application to states and are not used here.
# It has no commutator. Its widest integer that can encode x and z together has 256 bits.
include("harness.jl")
using .Harness
using BitIntegers
using LinearAlgebra
using Random

const eps2 = ZERO_TOL      # the tolerance its operators expect as a global
const ROOT = ENV["BINSIM_ROOT"]
include(joinpath(ROOT, "jl", "integer.jl"))
include(joinpath(ROOT, "jl", "binqubitabab.jl"))

word(n_qubits) = n_qubits <= 64 ? UInt64 : n_qubits <= 128 ? UInt128 : UInt256

function make_term(label, coeff, Ti)
    ops = [(q - 1, string(c)) for (q, c) in enumerate(label) if c != 'I']
    QubitOperatorABAB(ops, coeff, Ti, ComplexF64)
end

function build(ts, n_qubits)
    Ti = word(n_qubits)
    parts = [make_term(label, c, Ti) for (label, c) in ts]
    linearcombine(parts, fill(1.0, length(parts)), 0.0, ZERO_TOL)
end

product(a, b) = multiply([a, b], ZERO_TOL, ZERO_TOL)
commutator(a, b) = linearcombine([product(a, b), product(b, a)], [1.0, -1.0], 0.0, ZERO_TOL)

function add_string!(out, x, z, c, n_qubits)
    ops = Tuple{Int,Char}[]
    for q in 0:n_qubits-1
        xq, zq = (x >> q) & 1 == 1, (z >> q) & 1 == 1
        (xq || zq) && push!(ops, (q, xq ? (zq ? 'Y' : 'X') : 'Z'))
    end
    add_term!(out, ops, c / (1.0im)^count_ones(x & z))
end

function main()
    session = Session(ARGS)
    emit_meta(session, ENV["BINSIM_COMMIT"], "one-term sum", "no commutator of its own, multiply is used twice; up to 256 qubits; pinned upstream zero-product constructor is broken; one-term JIT warm-up avoids an artificial zero product")
    for p in session.points
        p.n_qubits > 256 && continue
        n = p.n_qubits
        terms(r, out) = foreach((x, z, c) -> add_string!(out, x, z, c, n), r.xs, r.zs, r.cs)
        run_sums(session, p, build, product, commutator, length, terms; warmup_terms=1)
        run_string(session, p, label -> make_term(label, 1.0, word(n)), product, terms)
    end
end

main()
