# Measuring frame shared by the Julia backends; the protocol is described in ../README.md.
# Compilation is not measured: every operation first runs on operands of two terms.
module Harness

using Printf

export Point, Session, Terms, add_term!, emit_meta, run_sums, run_string, ZERO_TOL

fixed_repeats() = parse(Int, get(ENV, "PE_BENCH_REPEATS", "0"))
function journal(sample=nothing, batch=1)
    haskey(ENV, "PE_BENCH_SAMPLE_JOURNAL") || return
    open(ENV["PE_BENCH_SAMPLE_JOURNAL"], "a") do io
        println(io, isnothing(sample) ? "{\"kind\":\"start\"}" : "{\"kind\":\"sample\",\"time_s\":$(sample),\"batch_size\":$(batch)}")
    end
end
const VERIFY_MAX_TERMS = 100
const ZERO_TOL = 1e-14

struct Point
    scan::String
    n_terms::Int
    n_qubits::Int
    weight::Int
    growth::Float64
    a::Vector{Tuple{String,Float64}}
    b::Vector{Tuple{String,Float64}}
end

mutable struct Session
    points::Vector{Point}
    out::IOStream
    budget::Float64
    max_call::Float64
    threads::Int
    stopped::Set{String}
end

function Session(args::Vector{String})
    length(args) == 4 || error("usage: <manifest> <out> <budget> <max-call>")
    points = Point[]
    for line in eachline(args[1])
        f = split(line)
        lines = readlines(String(f[6]))
        n_a, n_b = parse.(Int, split(lines[1]))
        term(s) = (p = split(s); (String(p[1]), parse(Float64, p[2])))
        push!(points, Point(String(f[1]), parse(Int, f[2]), parse(Int, f[3]), parse(Int, f[4]), parse(Float64, f[5]),
                            term.(lines[2:1+n_a]), term.(lines[2+n_a:1+n_a+n_b])))
    end
    Session(points, open(args[2], "a"), parse(Float64, args[3]), parse(Float64, args[4]),
            parse(Int, get(ENV, "JULIA_NUM_THREADS", "1")), Set{String}())
end

# Result terms, keyed like the JSON: sorted qubits, for example "0X,5Y".
const Terms = Dict{String,ComplexF64}

function add_term!(terms::Terms, ops::Vector{Tuple{Int,Char}}, value::Number)
    key = join(("$(q)$(c)" for (q, c) in sort(ops)), ",")
    terms[key] = get(terms, key, 0.0im) + value
end

terms_json(terms::Terms) = "{" * join((@sprintf("\"%s\":[%.17g,%.17g]", k, real(v), imag(v))
                                       for (k, v) in sort!(collect(terms); by=first) if abs(v) > 1e-12), ",") * "}"

emit(s::Session, line::String) = (println(s.out, line); flush(s.out))

emit_meta(s::Session, version, string_type, notes="") =
    emit(s, "{\"kind\":\"meta\",\"version\":\"$version\",\"string_type\":\"$string_type\",\"notes\":\"$notes\"}")

base(p::Point, op) = "\"scan\":\"$(p.scan)\",\"op\":\"$op\",\"n_terms\":$(p.n_terms),\"n_qubits\":$(p.n_qubits),\"weight\":" *
                     (p.weight < 0 ? "null" : string(p.weight))

samples_json(samples) = "[" * join((@sprintf("%.9e", x) for x in samples), ",") * "]"

function median_of(samples)
    v = sort(samples)
    n = length(v)
    isodd(n) ? v[(n+1)÷2] : (v[n÷2] + v[n÷2+1]) / 2
end

# Raw samples within about the budget; a call slower than the budget gives its one sample.
function measure(s::Session, call, count)
    journal()
    t0 = time_ns()
    first_result = call()
    one = (time_ns() - t0) / 1e9
    result_terms = count(first_result)
    fixed_repeats() == 0 && one > s.budget && return [one], result_terms
    most = one < 1e-3 ? 101.0 : 15.0
    repeats = fixed_repeats() > 0 ? fixed_repeats() : floor(Int, min(most, max(3.0, s.budget / max(one, 1e-9))))
    one < 0.05 && call()
    samples = Float64[]
    for _ in 1:repeats
        t0 = time_ns()
        call()
        push!(samples, (time_ns() - t0) / 1e9)
        journal(last(samples))
    end
    samples, result_terms
end

function run_op(s::Session, p::Point, op, call, count, terms)
    haskey(ENV, "PE_BENCH_OP") && ENV["PE_BENCH_OP"] != op && return
    key = "$(p.scan)/$op"
    key in s.stopped && return
    try
        samples, result_terms = measure(s, call, count)
        emit(s, "{\"kind\":\"time\",$(base(p, op)),\"times_s\":$(samples_json(samples)),\"result_terms\":$result_terms}")
        m = median_of(samples)
        @printf("[t=%d] %-10s %-12s terms=%5d qubits=%5d %12.3f ms (%dx)\n", s.threads, op, p.scan, p.n_terms, p.n_qubits, m * 1e3, length(samples))
        flush(stdout)
        if m * p.growth > s.max_call
            push!(s.stopped, key)
            after = startswith(p.scan, "qubits") ? p.n_qubits : p.n_terms
            emit(s, "{\"kind\":\"stopped\",\"scan\":\"$(p.scan)\",\"op\":\"$op\",\"after\":$after}")
        end
        if (s.threads == 1 || haskey(ENV, "PE_BENCH_VERIFY")) && p.n_terms <= VERIFY_MAX_TERMS
            out = Terms()
            terms(call(), out)
            emit(s, "{\"kind\":\"verify\",$(base(p, op)),\"terms\":$(terms_json(out))}")
        end
    catch err
        push!(s.stopped, key)
        message = replace(sprint(showerror, err), "\"" => "'", "\\" => "/", "\n" => " ")
        emit(s, "{\"kind\":\"error\",\"where\":{$(base(p, op))},\"message\":\"$message\"}")
    end
end

function run_sums(s::Session, p::Point, build, product, commutator, count, terms; warmup_terms=2)
    p.scan == "string" && return
    a0, b0 = build(p.a[1:min(warmup_terms, end)], p.n_qubits), build(p.b[1:min(warmup_terms, end)], p.n_qubits)
    for f in (product, commutator)
        r = f(a0, b0)
        count(r)
        terms(r, Terms())
    end
    a, b = build(p.a, p.n_qubits), build(p.b, p.n_qubits)
    run_op(s, p, "product", () -> product(a, b), count, terms)
    run_op(s, p, "commutator", () -> commutator(a, b), count, terms)
end

# Each product feeds the next, so the compiler cannot move it out of the loop or drop it,
# and the barrier keeps it from turning the loop into vector code that no single call has.
@noinline call_once(product, x, b) = product(x, b)

function batch_loop(product, a, b, batch)
    x = a
    for _ in 1:batch
        x = call_once(product, x, b)
    end
    Base.donotdelete(x)
end

function run_string(s::Session, p::Point, make, product, terms)
    p.scan == "string" || return
    a, b = make(p.a[1][1]), make(p.b[1][1])
    terms(product(a, b), Terms())
    batch_loop(product, a, b, 1)        # compiled before the batch size is chosen
    batch = 1
    while true
        t0 = time_ns()
        batch_loop(product, a, b, batch)
        ((time_ns() - t0) / 1e9 > 1e-3 || batch > 1 << 24) && break
        batch *= 4
    end
    samples = Float64[]
    journal()
    for _ in 1:(fixed_repeats() > 0 ? fixed_repeats() : 15)
        t0 = time_ns()
        batch_loop(product, a, b, batch)
        push!(samples, (time_ns() - t0) / 1e9 / batch)
        journal(last(samples), batch)
    end
    emit(s, "{\"kind\":\"time\",$(base(p, "string")),\"times_s\":$(samples_json(samples)),\"result_terms\":1}")
    @printf("[t=%d] string %5d qubits %12.1f ns\n", s.threads, p.n_qubits, median_of(samples) * 1e9)
    flush(stdout)
    if s.threads == 1 || haskey(ENV, "PE_BENCH_VERIFY")
        out = Terms()
        terms(product(a, b), out)
        emit(s, "{\"kind\":\"verify\",$(base(p, "string")),\"terms\":$(terms_json(out))}")
    end
end

end
