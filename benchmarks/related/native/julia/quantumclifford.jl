# QuantumClifford.jl has no sums of strings, only single strings with a phase of 1 or +-i.
# Sums are emulated here as a vector of its strings and a vector of coefficients:
# QuantumClifford forms every product, and this file merges equal strings in a Dict,
# which is not part of QuantumClifford. The sum timings therefore measure its string
# product plus this emulation.
include("harness.jl")
using .Harness
using QuantumClifford

make(label) = PauliOperator(0x0, [c == 'X' || c == 'Y' for c in label], [c == 'Z' || c == 'Y' for c in label])

# A sum is (strings, coefficients); every string has phase 0, its phase is in the coefficient.
build(ts, n_qubits) = ([make(label) for (label, _) in ts], ComplexF64[c for (_, c) in ts])

function combine(a, b, commutator::Bool)
    strings = eltype(a[1])[]
    coeffs = ComplexF64[]
    index = Dict{Vector{UInt64},Int}()
    for (sa, ca) in zip(a[1], a[2]), (sb, cb) in zip(b[1], b[2])
        commutator && comm(sa, sb) == 0x0 && continue
        p = sa * sb
        c = ca * cb * (1.0im)^Int(p.phase[]) * (commutator ? 2 : 1)
        p.phase[] = 0x0
        k = get(index, p.xz, 0)
        if k == 0
            push!(strings, p)
            push!(coeffs, c)
            index[p.xz] = length(strings)
        else
            coeffs[k] += c
        end
    end
    keep = findall(!iszero, coeffs)
    (strings[keep], coeffs[keep])
end

function add_string!(out, r, value)
    ops = Tuple{Int,Char}[]
    for q in 1:nqubits(r)
        x, z = r[q]
        (x || z) && push!(ops, (q - 1, x ? (z ? 'Y' : 'X') : 'Z'))
    end
    add_term!(out, ops, value)
end

function main()
    session = Session(ARGS)
    emit_meta(session, string(pkgversion(QuantumClifford)), "PauliOperator",
              "sums emulated: a vector of its strings and a vector of coefficients, merged in a Dict of the benchmark")
    for p in session.points
        run_sums(session, p, build, (a, b) -> combine(a, b, false), (a, b) -> combine(a, b, true),
                 r -> length(r[1]), (r, out) -> foreach((s, c) -> add_string!(out, s, c), r[1], r[2]))
        run_string(session, p, make, (a, b) -> a * b, (r, out) -> add_string!(out, r, (1.0im)^Int(r.phase[])))
    end
end

main()
