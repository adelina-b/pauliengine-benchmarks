# Measured adapters

The table describes the numerical sum and single-string interfaces. Phases and coefficients are retained except where the separate pair-loop suite explicitly measures a different output.

In the final weight-four refresh, the Python QubitHamiltonian factory selects sparse inputs using the default mean-weight criterion (support span at least 256 and mean weight at most span/256). The native adaptive benchmark wrapper uses the corresponding public sparse and dense classes, with dispatch and result conversion inside timing. The earlier C++ route constructs bit-vector QubitHamiltonians directly. See the per-point builds for the measured revision.

## Exact frontend adapters

`a` and `b` below are already-constructed operands. Cleanup explicitly present in a call is timed. `ZERO_TOL` in the wrappers is `1e-14`; omitted package arguments retain the pinned package's defaults, including any default relative tolerances. A function being “provided” means the adapter invokes that package API; it does not assert that the API uses a specialized commutator algorithm internally.

| Route | Sum representation / construction | Timed product | Timed commutator |
|---|---|---|---|
| PauliEngine | `QubitHamiltonian([(complex(c), sparse_dict), ...])` | `a * b` | Native API `a.commutator(b)` |
| PauLIB | `paulib.PauliSum(terms)`; input `canonicalize()` outside timing | `r = a * b; r.canonicalize()` | Package function `paulib.commutator(a, b)` |
| Qiskit `SparsePauliOp` | `SparsePauliOp.from_list(terms)` | `a.dot(b).simplify(atol=1e-14)` | Package `qiskit.quantum_info.commutator(a,b).simplify(atol=1e-14)` |
| Qiskit `SparseObservable` | `SparseObservable.from_list(terms)` | `b.compose(a).simplify(tol=1e-14)` | Manual `(b.compose(a) - a.compose(b)).simplify(tol=1e-14)`; `compose` applies its argument first |
| OpenFermion | `QubitOperator`; fill `.terms` with sparse qubit/Pauli keys | `r=a*b; r.compress(abs_tol=1e-14)` | Package `commutator(a,b)` followed by the same `compress` |
| PennyLane | `PauliSentence` of `PauliWord` keys | `r=a @ b; r.simplify(tol=1e-14)` | Package `a.commutator(b)` followed by the same `simplify` |
| Cirq | `PauliSum.from_pauli_strings(...)` of coefficient-carrying `PauliString`s | `a * b` | Manual `a * b - b * a` |
| pytket | `QubitPauliOperator` keyed by `QubitPauliString` | `r=a*b; r.compress(abs_tol=1e-14)` | Manual `r=a*b + (-1.0)*(b*a)` followed by the same `compress` |
| Stim | **No native sum class used**: Python lists of strings/coefficients, custom dictionary merge | All pairs: `sa * sb`; move `p.sign` into coefficient, reset sign, merge equal words, drop exact zeros | Custom pair loop skips `sa.commutes(sb)`; otherwise contributes `2*ca*cb*phase*(sa*sb)`; same custom merge |
| fast-pauli | `fast_pauli.PauliOp(coefficients, labels)` | `a @ b` | Manual `a @ b - b @ a` |
| PauLie | `PauliStringLinear([(complex(c), label), ...])` | `(a @ b).simplify()` | Manual `((a @ b) + (b @ a) * -1).simplify()` |
| zixy | `zixy.qubit.pauli.ComplexTermSum.from_iterable(..., n)` | `a * b` | Native API `a.commutator(b)` |
| struqture | `spins.PauliOperator` built using `PauliProduct` and `add_operator_product` | `(a * b).truncate(1e-14)` | Manual `(a * b - b * a).truncate(1e-14)` |
| Qulacs | `GeneralQuantumOperator(n)`; `add_operator(complex(c), sparse_text)` | `a * b` | Manual `a * b - b * a` |
| symmer | `PauliwordOp.from_list(labels, coefficients)` | `a * b` | Native API `a.commutator(b)` |
| fastfermion | `PauliPolynomial`, assembled from numerical monomials | `(a * b).compress(1e-14)` | Package `fastfermion.commutator(a,b).compress(1e-14)` |
| PauliStrings.py | `Operator(n)` with `(v,w)` `uint64` rows and phase-adjusted coefficients | `a * b`, then NumPy filter `abs(coeffs) >= 1e-14`, constructing the filtered operator | Package `operations.commutator_cpp(a,b)`, then the same timed NumPy filter |
| PauliArray | `Operator.from_labels_and_weights(labels, complex_array)` | `a.compose(b).simplify(threshold=1e-14)` | Package `pauliarray.pauli.operator.commutator(a,b).simplify(threshold=1e-14)` |

PauLIB stores phase-bearing strings with real-valued coefficients; real and imaginary contributions to one mathematical Pauli word can occupy separate entries. Its extraction combines these correctly. pytket coefficients are SymPy expressions, and struqture coefficients are `CalculatorComplex` values even in this numerical workload. That representation/dispatch overhead is part of the measured route.

### Single-string frontend representations

| Route | Single-string construction and timed product |
|---|---|
| PauliEngine | `PauliString((1+0j, sparse_dict))`; `a * b` |
| PauLIB | `paulib.PauliString(label)`; `a * b`, phase retained |
| Qiskit `SparsePauliOp` route | `qiskit.quantum_info.Pauli(label)`; `a.dot(b)` |
| PennyLane | `PauliWord(sparse_dict)`; `a @ b` returns its phase-carrying result |
| Cirq | Coefficient-one `cirq.PauliString`; `a * b` |
| Stim | `stim.PauliString(label)`; `a * b`, sign/phase retained |
| fast-pauli | `fast_pauli.PauliString(label)`; `a @ b`, returning phase and word |
| PauLie | `get_pauli_string(label)`; **both** `a.sign(b)` and `a @ b`, retaining the otherwise separate phase |
| zixy | `String(n, sparse_text)`; `a * b`, returning its coefficient-bearing term |
| Qulacs | Coefficient-one `PauliOperator`; `a * b` |
| fastfermion | `PauliString(sparse_pairs)`; `a * b`, phase-bearing monomial |
| PauliArray | `PauliArray.from_labels([label])`; `a.compose_pauli_array(b)`, retaining returned phase array |
| Qiskit `SparseObservable`, OpenFermion, pytket, struqture, symmer, PauliStrings.py | **One-term sums**, using that route's sum builder/product. No separate scalar-string adapter was used. |

“One-term sum” describes this adapter, not a proof that the package has no string-like type. These substitutions have additional container/cleanup overhead and must remain identifiable when interpreting the single-string panel.

## Exact native adapters

Each backend is a separate C++, Rust, or Julia program that times calls **inside that language**. Python launches it and supplies input files, but Python startup, serialization, process creation, and operand construction are outside its arithmetic samples. This is not always the same sum representation as the corresponding Python package route.

| Route | Sum representation | Timed product / commutator | Single-string route |
|---|---|---|---|
| PauliEngine C++ | `QubitHamiltonian<std::complex<double>>` of `PauliString<std::complex<double>>` | `a*b`; native `a.commutator(b)` | `PauliString<std::complex<double>>`, `a*b` |
| PauLIB C++ | `paulib::PauliSum<N,double>`; input canonicalized outside timing | Product `a*b`, then `canonicalize()`; package `paulib::commutator(a,b)`, then `canonicalize()` | `paulib::PauliString<N>`, `a*b`, phase in string |
| Stim C++ | Benchmark `Sum`: string vector plus complex coefficient vector | Custom all-pairs multiplication with `inplace_right_mul_returning_log_i_scalar`; sort/merge/drop exact zeros. Commutator skips commuting pairs and doubles the remaining product. | Copy left `stim::PauliString<W>`, apply the same phase-returning right multiplication; return word and phase |
| Qulacs C++ | `GeneralQuantumOperator` | `a*b`; manual `a*b - b*a` | `PauliOperator`, `a*b` |
| fastfermion C++ | `PauliPolynomial` | `(a*b).compress(1e-14)`; native `a.commutator(b).compress(1e-14)` | `PauliString` product returns `PauliMonomial` |
| fast-pauli C++ | `fast_pauli::PauliOp<double,std::complex<double>>` | `a*b`; manual two products, scale second by −1, `r.extend(other)` | `PauliString`, `a*b`, returning complex phase and word |
| tket C++ | Benchmark vector of `tket::CxPauliTensor` using dense Pauli maps | Tensor `ta*tb`, custom sort/merge/drop exact zeros; commutator uses `commutes_with` pruning and doubles anticommuting products | `CxPauliTensor`, `a*b` |
| zixy Rust | `TermSet<Complex64>` from `lincomb::from_vec_coeff_pairs` | `lincomb::mul` / native `lincomb::commutator`, then timed `drop_all_insignificant(1e-14)` | `PauliWord`; allocate output and `assign_mul_unchecked`, retaining returned phase |
| struqture Rust | `PauliOperator` with `CalculatorComplex` | `(a.clone()*b.clone()).truncate(1e-14)`; manual `((a.clone()*b.clone())-(b.clone()*a.clone())).truncate(1e-14)` | One-term sum; clone both operands and multiply, without sum cleanup |
| Qiskit Rust | `qiskit_quantum_info::sparse_observable::SparseObservable` | `b.compose(a).canonicalize(1e-14)`; manual `(b.compose(a)-a.compose(b)).canonicalize(1e-14)` | One-term `SparseObservable`, `b.compose(a)` without canonicalization |
| PauliStrings.jl | `Operator{P,ComplexF64}`, with `P=paulistringtype(n)` and Y phases in coefficients | `a*b`; package `commutator(a,b)` | `P` plus phase coefficient; `PauliStrings.prod(s1,s2)` and coefficient/phase multiplication |
| QuantumClifford.jl | Benchmark vector of `PauliOperator`s plus `ComplexF64` coefficients | String `sa*sb`, benchmark dictionary merge on `xz` words/drop exact zeros. Commutator uses `comm(sa,sb)` parity to skip commuting pairs and doubles the remaining product. | `PauliOperator`, `a*b`, phase retained |
| BinSim Julia | `QubitOperatorABAB` with `UInt64`, `UInt128`, or `UInt256`, and `ComplexF64`; input `linearcombine` outside timing | `multiply([a,b],1e-14,1e-14)`; manual two products combined with `linearcombine(...,[1,-1],0,1e-14)` | One-term `QubitOperatorABAB`, same `multiply` |

For struqture Rust, the public product consumes operands, so clones needed to preserve reusable inputs are **inside** the timed call. These clones are not free setup copies.

### Output work is not identical across every route

- **Stim, native tket, and QuantumClifford.jl:** sum containers and merging are supplied by the benchmark. Their sum curves measure library string arithmetic **plus wrapper arithmetic**, not a native package sum class. Stim's Python dictionary loop and native C++ sorting loop are also different implementations of the emulation.
- **fast-pauli:** its product merges within threads but can retain cross-thread duplicates; the manually formed commutator retains duplicates/zeros. The adapter does not add an unavailable final global canonicalization step. Mathematical validation combines coefficients outside timing.
- **Qulacs:** the commutator retains cancelled terms as zeros, with no extra cleanup in this adapter. Stored term count can therefore differ from a fully reduced result.
- **PauLIB:** phase-separated entries can differ in number from complex-coefficient canonical terms. Python product explicitly canonicalizes; its Python commutator calls the package function directly. The native adapter explicitly canonicalizes both outputs.
- **PauLie:** `simplify()` uses its own `1e-12` cutoff, and an empty result is represented by identity with coefficient zero.
- **PauliStrings.py:** filtering zeros is implemented as a timed NumPy operation, rather than the package's slower Python-loop cutoff helper.

Consequently it would be inaccurate to write that every timing returns an identically stored, fully canonical sum or applies exactly the same cancellation tolerance. They aim at the same mathematical operator, checked after convention/phase conversion; their representation and cleanup costs differ as listed. Do not impose equality of raw stored term counts as a scientific correctness criterion.

### Supported-size boundaries

| Route | Enforced/tested restriction |
|---|---|
| PauliStrings.py frontend | At most 64 qubits (`uint64` packed pair in this adapter) |
| fastfermion frontend/native | At most 128 qubits in these builds |
| BinSim native Julia | At most 256 qubits in the selected integer representation |
| PauLIB native | At most 1024 qubits in the wrapper's compiled template dispatch |
| PauLIB frontend | Checks the binding's `paulib.MAX_QUBITS`; the ordinary production grid through 4096 qubits is supported by the measured frontend. Do not apply the native wrapper's 1024 limit to it. |

Other routes remain subject to actual runtime/memory limits rather than an asserted universal size ceiling. The later Cirq/pytket adapters grow their initial 1100-qubit object cache **during untimed construction** for the new 2048/4096-qubit inputs; their package builds and arithmetic functions were retained.

BinSim's pinned source has a zero-result constructor path referring to undefined `BinaryQubit`. In the weight-four qubit sweep, only that identified error **and an independently verified exact-zero mathematical result** are recorded as unsupported. No timing for the broken result is accepted, and unrelated exceptions are not excused. Its Julia compilation warmup uses one term to avoid creating an artificial zero product.

## Separate string construction and Python pair loops

This suite follows `QPauLie/paulistring-comparison` commit `c4a54fe`, with labelled PauliEngine construction variants and a corrected PauliArray operator product. It is **not** the same benchmark as the calibrated single-string products described in [methodology](methodology.md).

- One thread, 1000 independently generated words, qubit lengths **10, 100, 1000, 3000, 6000, 8000, 10000, 12000**.
- Ten input draws, ten measured repetitions per draw. The historical adapters' original 20/5 attempt defaults do not control this cluster runner.
- `attempt = seed_base*1000 + i`; `Random(f"paulistring-comparison-{attempt}-{n}")`, then independent site choices from `IXYZ`. Unlike the ordinary sum generator, this list generator does not reject duplicate words.
- Construction measures building the entire 1000-element list, including the adapter's Python preprocessing. Arithmetic starts from a constructed list and walks over `itertools.combinations(words, 2)`: **499,500 unordered pairs** per timed loop. The stored sample is seconds for the whole loop, not automatically seconds per pair.

| Route | Construction | `commutes_with` workload | `multiply` workload |
|---|---|---|---|
| `pauliengine` | `PauliString(1.0, sparse_dict)` | `a.commutator(b)`: **commutator proxy**, not a Boolean test | `(a*b).naked()`: phase/coefficient discarded from returned representation |
| `unweighted` | `PauliString(sparse_dict)` | Same commutator proxy | Same `.naked()` product |
| `pauliengine_dense` | `PauliString(1.0, dense_text)` | Same proxy | Same `.naked()` product |
| `unweighted_dense` | `PauliString(dense_text)` | Same proxy | Same `.naked()` product |
| `stim` | `stim.PauliString(text)` | Boolean `a.commutes(b)` | `a*b`, phase retained |
| `pauliarray` | `PauliArray.from_labels(text)` | Boolean `a.commute_with(b)` | `a.compose_pauli_array(b)`, phase retained |
| `paulie` | `get_pauli_string(text)` | Boolean `a.commutes_with(b)` | `a @ b`, phase omitted; no `sign(b)` call in this legacy loop |

The additional `parts` route splits construction into seven alternatives: dictionary creation alone; coefficient plus dictionary; coefficient plus dense text; no coefficient plus dictionary; no coefficient plus dense text; no coefficient plus `(operator,qubit)` pairs; and no coefficient plus sparse text. Input-text-to-dictionary/pairs/sparse-text conversion remains inside those construction timings. Three extra pair loops measure unweighted `a.commutes(b)`, unweighted `a*b` without `.naked()`, and coefficient-carrying `a*b` without `.naked()`.

Construction timings retain the completed list until after the clock stops, then discard it. Arithmetic loops discard results within the loop. All ten `parts` subroutes retain separate records; they are not ten additional independent packages.

**Interpretation restriction:** Boolean commutation and constructing a full commutator are different tasks. Phase-free multiplication and phase-retaining multiplication are different tasks. The corrected PauliArray call computes operator composition, whereas the historical comparison used a tensor-product call. The datasets retain these output distinctions.
