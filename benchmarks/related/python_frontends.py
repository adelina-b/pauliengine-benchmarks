"""Runtime of the Python frontends of related Pauli-algebra packages.

Operations, on the same terms for every package (fixed seeds):

* **product**    — product of two sums of Pauli strings, equal operators merged
* **commutator** — commutator of two sums, equal operators merged, zeros dropped
* **string**     — product of two single dense Pauli strings

Each package uses its own idiom: the function it offers if there is one, otherwise
``a * b - b * a``. Merging and dropping zeros are timed when they are a separate step.
A package without a single-string type measures a one-term sum instead (``string_type``).
Building the operands is not timed.

Every package runs in its own process and, if ``--env-root`` provides one, in its own
virtual environment, because their dependency pins collide. Workers only need the
standard library and the measured package. ``OMP_NUM_THREADS``, ``RAYON_NUM_THREADS``
and the BLAS equivalents are set to the thread count. Pure Python and NumPy packages
are measured with one thread only.

A scan stops once the next point would take longer than ``--max-call``, predicted from
the growth of the scan, and a package is stopped after ``--lib-timeout`` seconds. What
was measured up to then is kept. On the small points the full result of every package
is compared with PauliEngine; the term counts are compared on all points.

Run (from the repo root, see ``README.md`` for the environments):

    python -m benchmarks.related.python_frontends --env-root <envs> \\
        --paulib-path <PauLIB>/python --paulib-build "g++ -O3 -march=native -ffast-math -fopenmp"
    python -m benchmarks.related.python_frontends --plot-only results/frontends/<file>.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import random
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

RESULTS = Path(__file__).resolve().parents[2] / "results" / "frontends"
OPERATIONS = ("product", "commutator")
VERIFY_TOL = 1e-10
VERIFY_MAX_TERMS = 100
ZERO_TOL = 1e-14                        # for the packages that ask for a threshold
THREAD_VARS = ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")

TERMS = [10, 32, 100, 316, 1000, 3162]
QUBITS = [8, 16, 32, 64, 128, 256, 512, 1024]
# name, title, scanned axis, values, fixed value, weight (None = dense), growth of the runtime per step
SCANS = [
    ("terms_dense", "dense strings, 64 qubits", "n_terms", TERMS, 64, None, 10.0),
    ("terms_local", "weight-4 strings, 64 qubits", "n_terms", TERMS, 64, 4, 10.0),
    ("qubits_dense", "dense strings, 316 terms", "n_qubits", QUBITS, 316, None, 2.0),
]
QUICK_SCANS = [
    ("terms_dense", "dense strings, 64 qubits", "n_terms", [10, 100], 64, None, 10.0),
    ("terms_local", "weight-4 strings, 64 qubits", "n_terms", [10, 100], 64, 4, 10.0),
    ("qubits_dense", "dense strings, 32 terms", "n_qubits", [8, 64, 256], 32, None, 2.0),
]
STRING_QUBITS = [8, 64, 128, 256, 512, 1024]
QUICK_STRING_QUBITS = [8, 64]


def random_terms(n_terms: int, n_qubits: int, weight, seed: str) -> list[tuple[str, float]]:
    """Distinct ``(dense Pauli string, real coefficient)`` terms, identical on every run."""
    rng = random.Random(seed)
    strings: dict[str, float] = {}
    while len(strings) < n_terms:
        if weight is None:
            s = "".join(rng.choice("IXYZ") for _ in range(n_qubits))
        else:
            chars = ["I"] * n_qubits
            for q in rng.sample(range(n_qubits), weight):
                chars[q] = rng.choice("XYZ")
            s = "".join(chars)
        strings.setdefault(s, rng.uniform(-1.0, 1.0))
    return list(strings.items())


def operands(name: str, n_terms: int, n_qubits: int, weight):
    return tuple(random_terms(n_terms, n_qubits, weight, f"{name}-{n_terms}-{n_qubits}-{tag}") for tag in "ab")


def sparse(label: str) -> list[tuple[int, str]]:
    return [(q, ch) for q, ch in enumerate(label) if ch not in "I_1"]


def sparse_text(label: str) -> str:
    return " ".join(f"{ch}{q}" for q, ch in sparse(label))


def key_of_label(label: str) -> tuple:
    return tuple(sparse(label))


def key_of_tokens(text: str) -> tuple:
    """Key of a text like ``X0 Y1``; an empty text or a lone ``I`` is the identity."""
    return tuple(sorted((int(tok[1:]), tok[0]) for tok in text.split() if tok != "I"))


def split_phase(label: str) -> tuple[complex, str]:
    """Split a label like ``-iXY`` into its phase and the bare Pauli string."""
    phase: complex = 1
    if label[:1] in "+-":
        phase = -1 if label[0] == "-" else 1
        label = label[1:]
    if label[:1] == "i":
        phase *= 1j
        label = label[1:]
    return phase, label


@dataclass
class Adapter:
    """How one package builds operands and computes the operations."""

    build: Callable | None = None       # list of (label, coefficient) -> operand
    product: Callable | None = None
    commutator: Callable | None = None
    count: Callable | None = None       # result -> number of stored terms
    terms: Callable | None = None       # result -> {key: coefficient}
    string: Callable | None = None      # label -> single string
    string_product: Callable | None = None
    string_terms: Callable | None = None
    string_type: str = "one-term sum"
    max_qubits: int | None = None
    notes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):            # a package without strings multiplies one-term sums
        if self.string is None and self.build is not None:
            self.string = lambda label: self.build([(label, 1.0)])
            self.string_product = self.product
            self.string_terms = self.terms


def adapt_pauliengine(args) -> Adapter:
    import pauliengine as pe

    def terms(r):
        return {tuple(sorted((int(q), ch) for q, ch in ops.items())): complex(c) for c, ops in r.to_dictionary()}

    def string_terms(r):
        coeff, ops = r.to_dictionary()
        return {tuple(sorted((int(q), ch) for q, ch in ops.items())): complex(coeff)}

    return Adapter(
        build=lambda ts: pe.QubitHamiltonian([(complex(c), dict(sparse(s))) for s, c in ts]),
        product=lambda a, b: a * b, commutator=lambda a, b: a.commutator(b), count=len, terms=terms,
        string=lambda s: pe.PauliString((1 + 0j, dict(sparse(s)))), string_product=lambda a, b: a * b,
        string_terms=string_terms, string_type="PauliString")


def adapt_pauliengine_gxx(args) -> Adapter:
    """PauliEngine built with g++ in its own environment; it loads the MinGW runtime."""
    if hasattr(os, "add_dll_directory") and args.dll_dir:
        os.add_dll_directory(args.dll_dir)
    return adapt_pauliengine(args)


def adapt_paulib(args) -> Adapter:
    if hasattr(os, "add_dll_directory") and args.dll_dir:
        os.add_dll_directory(args.dll_dir)
    sys.path.insert(0, args.paulib_path)
    import paulib

    def build(ts):
        s = paulib.PauliSum(ts)
        s.canonicalize()
        return s

    def product(a, b):
        r = a * b
        r.canonicalize()
        return r

    def terms(r):
        out: dict = {}
        for i in range(len(r)):
            ps, coeff = r[i]
            phase, text = split_phase(ps.to_string())
            key = key_of_label(text)
            out[key] = out.get(key, 0) + phase * coeff
        return out

    def string_terms(r):
        phase, text = split_phase(r.to_string())
        return {key_of_label(text): phase}

    return Adapter(build=build, product=product, commutator=paulib.commutator, count=len, terms=terms,
                   string=paulib.PauliString, string_product=lambda a, b: a * b, string_terms=string_terms,
                   string_type="PauliString", max_qubits=paulib.MAX_QUBITS,
                   notes={"product": "stores real and imaginary part as separate entries"})


def adapt_qiskit_spo(args) -> Adapter:
    from qiskit.quantum_info import Pauli, SparsePauliOp, commutator

    def terms(r):
        return {key_of_label(s): complex(c) for s, c in r.to_list()}

    def string_terms(r):
        phase, text = split_phase(r.to_label())
        return {key_of_label(text): phase}

    return Adapter(build=SparsePauliOp.from_list,
                   product=lambda a, b: a.dot(b).simplify(atol=ZERO_TOL),
                   commutator=lambda a, b: commutator(a, b).simplify(atol=ZERO_TOL),
                   count=len, terms=terms, string=Pauli, string_product=lambda a, b: a.dot(b),
                   string_terms=string_terms, string_type="Pauli")


def adapt_qiskit_so(args) -> Adapter:
    from qiskit.quantum_info import SparseObservable

    def terms(r):
        n = r.num_qubits
        return {tuple(sorted((n - 1 - q, ch) for q, ch in zip(qubits, text))): complex(c)
                for text, qubits, c in r.to_sparse_list()}

    return Adapter(build=SparseObservable.from_list,
                   product=lambda a, b: b.compose(a).simplify(tol=ZERO_TOL),    # compose applies its argument first
                   commutator=lambda a, b: (b.compose(a) - a.compose(b)).simplify(tol=ZERO_TOL),
                   count=lambda r: r.num_terms, terms=terms)


def adapt_openfermion(args) -> Adapter:
    from openfermion import QubitOperator, commutator

    def build(ts):
        op = QubitOperator()
        for s, c in ts:
            op.terms[tuple(sparse(s))] = complex(c)
        return op

    def product(a, b):
        r = a * b
        r.compress(abs_tol=ZERO_TOL)
        return r

    def comm(a, b):
        r = commutator(a, b)
        r.compress(abs_tol=ZERO_TOL)
        return r

    return Adapter(build=build, product=product, commutator=comm, count=lambda r: len(r.terms),
                   terms=lambda r: {tuple(sorted(k)): complex(c) for k, c in r.terms.items()})


def adapt_pennylane(args) -> Adapter:
    from pennylane.pauli import PauliSentence, PauliWord

    def product(a, b):
        r = a @ b
        r.simplify(tol=ZERO_TOL)
        return r

    def comm(a, b):
        r = a.commutator(b)
        r.simplify(tol=ZERO_TOL)
        return r

    def terms(r):
        return {tuple(sorted(dict(w).items())): complex(c) for w, c in r.items()}

    return Adapter(build=lambda ts: PauliSentence({PauliWord(dict(sparse(s))): complex(c) for s, c in ts}),
                   product=product, commutator=comm, count=len, terms=terms,
                   string=lambda s: PauliWord(dict(sparse(s))), string_product=lambda a, b: a @ b,
                   string_terms=terms, string_type="PauliWord")


def adapt_cirq(args) -> Adapter:
    import cirq

    qubits = cirq.LineQubit.range(1100)
    paulis = {"X": cirq.X, "Y": cirq.Y, "Z": cirq.Z}

    def string(label, coeff=1.0):
        if len(label)>len(qubits):
            qubits.extend(cirq.LineQubit(i) for i in range(len(qubits),len(label)))
        return cirq.PauliString({qubits[q]: paulis[ch] for q, ch in sparse(label)}, coefficient=coeff)

    def key(ps):
        return tuple(sorted((q.x, str(p)) for q, p in ps.items()))

    return Adapter(build=lambda ts: cirq.PauliSum.from_pauli_strings([string(s, complex(c)) for s, c in ts]),
                   product=lambda a, b: a * b, commutator=lambda a, b: a * b - b * a, count=len,
                   terms=lambda r: {key(ps): complex(ps.coefficient) for ps in r},
                   string=string, string_product=lambda a, b: a * b,
                   string_terms=lambda r: {key(r): complex(r.coefficient)}, string_type="PauliString")


def adapt_pytket(args) -> Adapter:
    from pytket.circuit import Qubit
    from pytket.pauli import Pauli, QubitPauliString
    from pytket.utils import QubitPauliOperator

    qubits = [Qubit(i) for i in range(1100)]
    paulis = {"X": Pauli.X, "Y": Pauli.Y, "Z": Pauli.Z}

    def build(ts):
        n=max((len(s) for s,c in ts),default=0)
        if n>len(qubits):qubits.extend(Qubit(i) for i in range(len(qubits),n))
        out = {}
        for s, c in ts:
            ops = sparse(s)
            out[QubitPauliString([qubits[q] for q, _ in ops], [paulis[ch] for _, ch in ops])] = complex(c)
        return QubitPauliOperator(out)

    def product(a, b):
        r = a * b
        r.compress(abs_tol=ZERO_TOL)
        return r

    def comm(a, b):
        r = a * b + (-1.0) * (b * a)
        r.compress(abs_tol=ZERO_TOL)
        return r

    def terms(r):
        return {tuple(sorted((q.index[0], p.name) for q, p in k.map.items())): complex(c)
                for k, c in r.get_dict().items()}

    return Adapter(build=build, product=product, commutator=comm, count=lambda r: len(r.get_dict()), terms=terms,
                   notes={"all": "coefficients are sympy expressions"})


STIM_SUM_NOTE = ("Stim has no sums of strings: they are emulated as a list of Stim strings and a list of "
                 "coefficients; Stim forms every product, and equal strings are merged in a Python dict, "
                 "which is not part of Stim")


def adapt_stim(args) -> Adapter:
    import stim

    # A sum is (strings, coefficients); every string carries the sign +1 and its phase
    # is moved into the coefficient, so equal operators have equal text.
    def build(ts):
        return [stim.PauliString(s) for s, _ in ts], [complex(c) for _, c in ts]

    def combine(a, b, commutator):
        merged = {}
        for sa, ca in zip(*a):
            for sb, cb in zip(*b):
                if commutator and sa.commutes(sb):
                    continue
                p = sa * sb
                c = ca * cb * p.sign * (2 if commutator else 1)
                p.sign = 1
                entry = merged.get(str(p))
                if entry is None:
                    merged[str(p)] = [p, c]
                else:
                    entry[1] += c
        kept = [(p, c) for p, c in merged.values() if c != 0]
        return [p for p, _ in kept], [c for _, c in kept]

    def terms(r):
        return {key_of_label(split_phase(str(p))[1]): c for p, c in zip(*r)}

    def string_terms(r):
        _, label = split_phase(str(r))
        return {key_of_label(label): complex(r.sign)}

    return Adapter(build=build, product=lambda a, b: combine(a, b, False), commutator=lambda a, b: combine(a, b, True),
                   count=lambda r: len(r[0]), terms=terms,
                   string=stim.PauliString, string_product=lambda a, b: a * b, string_terms=string_terms,
                   string_type="PauliString", notes={"all": STIM_SUM_NOTE})


def adapt_fast_pauli(args) -> Adapter:
    # On Windows the wheel only builds with MinGW (MSVC rejects -Wextra), so the module
    # needs the MinGW runtime.
    if hasattr(os, "add_dll_directory") and args.dll_dir:
        os.add_dll_directory(args.dll_dir)
    import fast_pauli as fp

    def build(ts):
        return fp.PauliOp([complex(c) for _, c in ts], [s for s, _ in ts])

    def terms(r):
        out: dict[tuple, complex] = {}
        for s, c in zip(r.pauli_strings_as_str, r.coeffs):
            key = key_of_label(s)
            out[key] = out.get(key, 0j) + complex(c)
        return out

    def string_terms(r):
        phase, s = r
        return {key_of_label(str(s)): complex(phase)}

    # There is no commutator: a @ b - b @ a, where - appends the second product unmerged.
    return Adapter(build=build, product=lambda a, b: a @ b, commutator=lambda a, b: a @ b - b @ a,
                   count=lambda r: r.n_pauli_strings, terms=terms,
                   string=fp.PauliString, string_product=lambda a, b: a @ b, string_terms=string_terms,
                   string_type="PauliString",
                   notes={"all": "native C++ build; the product merges per thread only, and the commutator "
                                 "a @ b - b @ a keeps duplicates and zeros"})


def adapt_paulie(args) -> Adapter:
    from paulie import PauliStringLinear, get_pauli_string

    # PauliStringLinear is PauLie's sum. Its @ forms all products without merging them and
    # simplify() merges equal strings; it has no commutator, so that is (a @ b - b @ a).
    def build(ts):
        return PauliStringLinear([(complex(c), s) for s, c in ts])

    def terms(r):
        out: dict[tuple, complex] = {}
        for c, s in r.combinations:
            key = key_of_label(str(s))
            out[key] = out.get(key, 0j) + complex(c)
        return out

    def string_terms(r):
        phase, s = r
        return {key_of_label(str(s)): complex(phase)}

    return Adapter(build=build, product=lambda a, b: (a @ b).simplify(),
                   commutator=lambda a, b: ((a @ b) + (b @ a) * -1).simplify(),
                   count=lambda r: len(r.combinations), terms=terms,
                   string=get_pauli_string, string_product=lambda a, b: (a.sign(b), a @ b), string_terms=string_terms,
                   string_type="PauliString",
                   notes={"all": "simplify() drops coefficients below 1e-12; an empty result is the identity "
                                 "with coefficient 0"})


def adapt_zixy(args) -> Adapter:
    import zixy.qubit.pauli as p

    def build(ts):
        return p.ComplexTermSum.from_iterable([(sparse_text(s), complex(c)) for s, c in ts], len(ts[0][0]))

    def terms(r):
        return {key_of_tokens(t.string.to_str()): complex(t.coeff) for t in r}

    def string_terms(r):
        return {key_of_tokens(r.string.to_str()): complex(r.coeff)}

    return Adapter(build=build, product=lambda a, b: a * b, commutator=lambda a, b: a.commutator(b), count=len,
                   terms=terms, string=lambda s: p.String(len(s), sparse_text(s)), string_product=lambda a, b: a * b,
                   string_terms=string_terms, string_type="String")


def adapt_struqture(args) -> Adapter:
    from struqture_py import spins

    def build(ts):
        op = spins.PauliOperator()
        for s, c in ts:
            prod = spins.PauliProduct()
            for q, ch in sparse(s):
                prod = prod.set_pauli(q, ch)
            op.add_operator_product(prod, complex(c))
        return op

    def terms(r):
        out = {}
        for k in r.keys():
            text = str(k)
            ops = []
            digits = ""
            for ch in text:
                if ch.isdigit():
                    digits += ch
                elif ch in "XYZ":
                    ops.append((int(digits), ch))
                    digits = ""
            v = r.get(k)
            out[tuple(sorted(ops))] = complex(float(v.real), float(v.imag))
        return out

    return Adapter(build=build, product=lambda a, b: (a * b).truncate(ZERO_TOL),
                   commutator=lambda a, b: (a * b - b * a).truncate(ZERO_TOL),
                   count=lambda r: len(r.keys()), terms=terms,
                   notes={"all": "coefficients are CalculatorComplex, which also allow symbols"})


def adapt_qulacs(args) -> Adapter:
    from qulacs import GeneralQuantumOperator, PauliOperator

    def text(s):
        return " ".join(f"{ch} {q}" for q, ch in sparse(s))

    def build(ts):
        op = GeneralQuantumOperator(len(ts[0][0]))
        for s, c in ts:
            op.add_operator(complex(c), text(s))
        return op

    def key(term):
        names = {1: "X", 2: "Y", 3: "Z"}
        return tuple(sorted((q, names[i]) for q, i in zip(term.get_index_list(), term.get_pauli_id_list())))

    def terms(r):
        out = {}
        for i in range(r.get_term_count()):
            t = r.get_term(i)
            out[key(t)] = out.get(key(t), 0) + complex(t.get_coef())
        return out

    return Adapter(build=build, product=lambda a, b: a * b, commutator=lambda a, b: a * b - b * a,
                   count=lambda r: r.get_term_count(), terms=terms,
                   string=lambda s: PauliOperator(text(s), 1.0), string_product=lambda a, b: a * b,
                   string_terms=lambda r: {key(r): complex(r.get_coef())}, string_type="PauliOperator",
                   notes={"commutator": "keeps terms that cancelled, as zeros; no function to drop them"})


def adapt_symmer(args) -> Adapter:
    import warnings
    warnings.simplefilter("ignore")
    from symmer import PauliwordOp

    return Adapter(build=lambda ts: PauliwordOp.from_list([s for s, _ in ts], [complex(c) for _, c in ts]),
                   product=lambda a, b: a * b, commutator=lambda a, b: a.commutator(b), count=lambda r: r.n_terms,
                   terms=lambda r: {key_of_label(k): complex(v) for k, v in r.to_dictionary.items()})


def adapt_fastfermion(args) -> Adapter:
    import fastfermion as ff

    def build(ts):
        out = ff.PauliPolynomial()
        for s, c in ts:
            out += ff.PauliPolynomial(sparse(s), complex(c))
        return out

    def terms(r):
        return {key_of_tokens(str(k)): complex(c) for k, c in r.terms.items()}

    return Adapter(build=build, product=lambda a, b: (a * b).compress(ZERO_TOL),
                   commutator=lambda a, b: ff.commutator(a, b).compress(ZERO_TOL),
                   count=lambda r: len(r.terms), terms=terms,
                   string=lambda s: ff.PauliString(sparse(s)), string_product=lambda a, b: a * b,
                   string_terms=lambda r: terms(ff.PauliPolynomial(r)), string_type="PauliString",
                   max_qubits=ff.MAX_QUBITS)


def adapt_paulistrings(args) -> Adapter:
    if hasattr(os, "add_dll_directory") and args.dll_dir:
        os.add_dll_directory(args.dll_dir)
    import numpy as np
    import paulistrings as ps
    from paulistrings import inout, operations

    def build(ts):
        n = len(ts[0][0])
        rows, coeffs = [], []
        for s, c in ts:
            v, w, phase = inout.string_to_vw(s)
            rows.append((v, w))
            coeffs.append(complex(c) * phase)
        out = ps.Operator(n)
        out.strings = np.array(rows, dtype=np.uint64)
        out.coeffs = np.array(coeffs)
        return out

    def drop_zeros(r):                  # the package's own cutoff is a Python loop over the terms
        keep = np.abs(r.coeffs) >= ZERO_TOL
        return operations.new_operator(r.N, r.strings[keep], r.coeffs[keep])

    def terms(r):
        out = {}
        for (v, w), c in zip(r.strings, r.coeffs):
            text, phase = inout.vw_to_string(v, w, r.N)
            out[key_of_label(text)] = complex(c) / phase
        return out

    return Adapter(build=build, product=lambda a, b: drop_zeros(a * b),
                   commutator=lambda a, b: drop_zeros(operations.commutator_cpp(a, b)), count=len, terms=terms,
                   max_qubits=64)


def adapt_pauliarray(args) -> Adapter:
    import numpy as np
    from pauliarray.pauli.operator import Operator, commutator
    from pauliarray.pauli.pauli_array import PauliArray

    def terms(r):
        w = r.wpaulis
        return {key_of_label(str(s)): complex(c) for s, c in zip(w.paulis.to_labels(), w.weights)}

    def string_terms(r):
        paulis, phases = r
        return {key_of_label(str(paulis.to_labels()[0])): complex(phases[0])}

    return Adapter(build=lambda ts: Operator.from_labels_and_weights([s for s, _ in ts], np.array([c for _, c in ts], dtype=complex)),
                   product=lambda a, b: a.compose(b).simplify(threshold=ZERO_TOL),
                   commutator=lambda a, b: commutator(a, b).simplify(threshold=ZERO_TOL),
                   count=lambda r: r.num_terms, terms=terms,
                   string=lambda s: PauliArray.from_labels([s]), string_product=lambda a, b: a.compose_pauli_array(b),
                   string_terms=string_terms, string_type="PauliArray of one")


# display name, adapter, distribution for the version, kind, measured with several threads
LIBRARIES = {
    "pauliengine": ("PauliEngine", adapt_pauliengine, "pauliengine", "C++", True),
    "pauliengine_gxx": ("PauliEngine, g++", adapt_pauliengine_gxx, "pauliengine", "C++", True),
    "paulib": ("PauLIB", adapt_paulib, None, "C++", True),
    "qiskit_spo": ("Qiskit SparsePauliOp", adapt_qiskit_spo, "qiskit", "NumPy + Rust", True),
    "qiskit_so": ("Qiskit SparseObservable", adapt_qiskit_so, "qiskit", "Rust", True),
    "zixy": ("zixy", adapt_zixy, "zixy", "Rust", True),
    "fast_pauli": ("fast-pauli", adapt_fast_pauli, "fast_pauli", "C++", True),
    "paulie": ("PauLie", adapt_paulie, "paulie", "Python", False),
    "struqture": ("struqture", adapt_struqture, "struqture-py", "Rust", True),
    "qulacs": ("Qulacs", adapt_qulacs, "qulacs", "C++", True),
    "fastfermion": ("fastfermion", adapt_fastfermion, "fastfermion", "C++", True),
    "paulistrings": ("PauliStrings.py", adapt_paulistrings, None, "C++", True),
    "stim": ("Stim, sums emulated", adapt_stim, "stim", "C++", True),
    "pauliarray": ("PauliArray", adapt_pauliarray, "pauliarray", "NumPy", False),
    "symmer": ("symmer", adapt_symmer, "symmer", "NumPy", False),
    "openfermion": ("OpenFermion", adapt_openfermion, "openfermion", "Python", False),
    "pennylane": ("PennyLane", adapt_pennylane, "pennylane", "Python", False),
    "cirq": ("Cirq", adapt_cirq, "cirq-core", "Python", False),
    "pytket": ("pytket", adapt_pytket, "pytket", "Python + sympy", False),
}
ENVIRONMENTS = {"qiskit_spo": "qiskit", "qiskit_so": "qiskit"}  # one environment holds both


def measure(fn: Callable, count: Callable | None, budget_s: float) -> tuple[list[float], Any]:
    """Raw samples of ``fn`` within about ``budget_s`` and the first result's term count.

    A call slower than the budget gives its one sample. Like the others it includes
    freeing the result, but not counting its terms.
    """
    gc.collect()
    t0 = time.perf_counter()
    result = fn()
    t1 = time.perf_counter()
    terms = int(count(result)) if count else None
    t2 = time.perf_counter()
    del result
    one = time.perf_counter() - t2 + t1 - t0
    if one > budget_s:
        return [one], terms
    repeats = int(min(15, max(3, budget_s / max(one, 1e-9))))
    if one < 0.05:
        fn()
    gc.collect()
    gc.disable()
    try:
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            samples.append(time.perf_counter() - t0)
    finally:
        gc.enable()
    return samples, terms


def measure_string(op: Callable, a, b, budget_s: float) -> list[float]:
    """Time per call of ``op`` in batches long enough for the clock."""
    batch = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(batch):
            op(a, b)
        if time.perf_counter() - t0 > 1e-3 or batch > 1_000_000:
            break
        batch *= 4

    def run():
        for _ in range(batch):
            op(a, b)

    samples, _ = measure(run, None, budget_s)
    return [s / batch for s in samples]


def serial_terms(mapping: dict) -> dict:
    return {",".join(f"{q}{ch}" for q, ch in sorted(k)): [complex(v).real, complex(v).imag]
            for k, v in mapping.items() if abs(v) > 1e-12}


def worker(lib: str, args) -> None:
    """Measure one package at the thread count of this process; one JSON line per point."""
    from importlib.metadata import PackageNotFoundError, version

    scans = QUICK_SCANS if args.quick else SCANS
    threads = int(os.environ["OMP_NUM_THREADS"])
    verify = threads == 1
    with open(args.out, "a", encoding="utf-8") as out:
        def emit(record):
            out.write(json.dumps(record) + "\n")
            out.flush()

        name, factory, distribution, _, _ = LIBRARIES[lib]
        try:
            adapter = factory(args)
        except Exception as exc:  # noqa: BLE001 - reported per package in the result file
            emit({"kind": "error", "where": "import", "message": repr(exc)})
            raise
        try:
            emit({"kind": "meta", "version": version(distribution) if distribution else None,
                  "string_type": adapter.string_type, "notes": adapter.notes})
        except PackageNotFoundError:
            emit({"kind": "meta", "version": None, "string_type": adapter.string_type, "notes": adapter.notes})

        calls = {"product": adapter.product, "commutator": adapter.commutator}
        for scan, _, axis, values, fixed, weight, growth in scans:
            if adapter.build is None:
                break
            stopped = set()
            for value in values:
                n_terms, n_qubits = (value, fixed) if axis == "n_terms" else (fixed, value)
                if adapter.max_qubits and n_qubits > adapter.max_qubits:
                    continue
                terms_a, terms_b = operands(scan, n_terms, n_qubits, weight)
                a, b = adapter.build(terms_a), adapter.build(terms_b)
                for op in OPERATIONS:
                    if op in stopped:
                        continue
                    base = {"scan": scan, "op": op, "n_terms": n_terms, "n_qubits": n_qubits, "weight": weight}
                    fn = lambda: calls[op](a, b)   # noqa: B023 - called within this iteration
                    try:
                        samples, count = measure(fn, adapter.count, args.budget)
                    except Exception as exc:  # noqa: BLE001 - a package failing on a point stops its scan
                        emit({"kind": "error", "where": base, "message": repr(exc)})
                        stopped.add(op)
                        continue
                    emit({"kind": "time", **base, "times_s": samples, "result_terms": count})
                    median = statistics.median(samples)
                    print(f"[{lib} t={threads}] {op:10} {scan:12} terms={n_terms:5} qubits={n_qubits:5}  "
                          f"{median * 1e3:12.3f} ms  ({len(samples)}x)", flush=True)
                    if median * growth > args.max_call:
                        stopped.add(op)
                        emit({"kind": "stopped", "scan": scan, "op": op, "after": value})
                    if verify and n_terms <= VERIFY_MAX_TERMS:
                        emit({"kind": "verify", **base, "terms": serial_terms(adapter.terms(fn()))})

        for n_qubits in QUICK_STRING_QUBITS if args.quick else STRING_QUBITS:
            if adapter.string is None or (adapter.max_qubits and n_qubits > adapter.max_qubits):
                continue
            base = {"scan": "string", "op": "string", "n_terms": 1, "n_qubits": n_qubits, "weight": None}
            labels = [t[0][0] for t in operands("string", 1, n_qubits, None)]
            a, b = adapter.string(labels[0]), adapter.string(labels[1])
            try:
                samples = measure_string(adapter.string_product, a, b, min(args.budget, 1.0))
            except Exception as exc:  # noqa: BLE001 - see above
                emit({"kind": "error", "where": base, "message": repr(exc)})
                break
            emit({"kind": "time", **base, "times_s": samples, "result_terms": 1})
            print(f"[{lib} t={threads}] string {n_qubits:5} qubits {statistics.median(samples) * 1e9:12.1f} ns", flush=True)
            if verify:
                emit({"kind": "verify", **base, "terms": serial_terms(adapter.string_terms(adapter.string_product(a, b)))})


def environment_python(lib: str, env_root: Path | None) -> str:
    if env_root:
        directory = env_root / ENVIRONMENTS.get(lib, lib)
        for candidate in (directory / "Scripts" / "python.exe", directory / "bin" / "python"):
            if candidate.exists():
                return str(candidate)
    return sys.executable


def environment_name(lib: str, env_root: Path | None) -> str:
    """Name stored with the results, which are shared, so never a local path."""
    return "main" if environment_python(lib, env_root) == sys.executable else ENVIRONMENTS.get(lib, lib)


def run_worker(lib: str, threads: int, args, out: Path) -> str | None:
    command = [environment_python(lib, args.env_root), str(Path(__file__).resolve()), "--worker", lib, "--out", str(out),
               "--budget", str(args.budget), "--max-call", str(args.max_call)]
    for flag, value in (("--paulib-path", args.paulib_path), ("--dll-dir", args.dll_dir)):
        if value:
            command += [flag, value]
    if args.quick:
        command.append("--quick")
    env = {**os.environ, **{var: str(threads) for var in THREAD_VARS}}
    try:
        code = subprocess.run(command, env=env, timeout=args.lib_timeout).returncode
    except subprocess.TimeoutExpired:
        return f"stopped after {args.lib_timeout:.0f} s"
    return f"exit code {code}" if code else None


def paulib_commit(path: str | None) -> str | None:
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip() if path else None
    except (OSError, subprocess.CalledProcessError):
        return None


def compare_results(records: dict[tuple, dict]) -> dict[str, Any]:
    """Compare every package's full results with PauliEngine."""
    per_library: dict[str, dict] = {}
    for key, by_lib in records.items():
        reference = by_lib.get("pauliengine")
        if reference is None:
            continue
        for lib, terms in by_lib.items():
            if lib == "pauliengine":
                continue
            worst = max((abs(complex(*terms.get(k, (0, 0))) - complex(*reference.get(k, (0, 0))))
                         for k in {*terms, *reference}), default=0.0)
            entry = per_library.setdefault(lib, {"checked": 0, "max_deviation": 0.0, "failures": []})
            entry["checked"] += 1
            entry["max_deviation"] = max(entry["max_deviation"], worst)
            if worst > VERIFY_TOL:
                entry["failures"].append({"point": list(key), "deviation": worst})
    return per_library


def run(args) -> Path:
    compilers = "pauliengine_gxx" in args.libs
    if compilers and environment_name("pauliengine_gxx", args.env_root) == "main":
        raise SystemExit("pauliengine_gxx needs its own g++ build in <env-root>/pauliengine_gxx")
    results = args.results_dir
    results.mkdir(parents=True, exist_ok=True)
    stem = f"frontends-{dt.datetime.now():%Y%m%d-%H%M%S}"
    all_threads = args.threads
    merged: dict[tuple, dict] = {}
    verify_records: dict[tuple, dict] = {}
    info: dict[str, dict] = {}
    for lib in args.libs:
        threads_list = all_threads if LIBRARIES[lib][4] else all_threads[:1]
        info[lib] = {"name": LIBRARIES[lib][0], "kind": LIBRARIES[lib][3], "threads": threads_list, "errors": [],
                     "stopped": [], "environment": environment_name(lib, args.env_root)}
        for threads in threads_list:
            scratch = results / f"{stem}.{lib}.t{threads}.part"
            problem = run_worker(lib, threads, args, scratch)
            if problem:
                info[lib]["errors"].append({"threads": threads, "message": problem})
            for line in scratch.read_text(encoding="utf-8").splitlines() if scratch.exists() else []:
                r = json.loads(line)
                if r["kind"] == "meta":
                    info[lib].update(version=r["version"], string_type=r["string_type"], notes=r["notes"])
                elif r["kind"] == "error":
                    info[lib]["errors"].append({"threads": threads, "where": r["where"], "message": r["message"]})
                elif r["kind"] == "stopped":
                    info[lib]["stopped"].append({"threads": threads, "scan": r["scan"], "op": r["op"], "after": r["after"]})
                elif r["kind"] == "verify":
                    verify_records.setdefault((r["scan"], r["op"], r["n_terms"], r["n_qubits"]), {})[lib] = r["terms"]
                else:
                    key = (r["scan"], r["op"], r["n_terms"], r["n_qubits"])
                    rec = merged.setdefault(key, {k: r[k] for k in ("scan", "op", "n_terms", "n_qubits", "weight")})
                    rec[f"{lib}_t{threads}_times_s"] = r["times_s"]
                    rec[f"{lib}_t{threads}_result_terms"] = r["result_terms"]
            if scratch.exists():
                scratch.unlink()

    from ..utils import hardware
    scans = QUICK_SCANS if args.quick else SCANS
    payload = {
        "schema_version": 2,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "benchmark": "python_frontends",
        "config": {"threads": all_threads, "budget_s": args.budget, "max_call_s": args.max_call,
                   "lib_timeout_s": args.lib_timeout, "quick": args.quick,
                   "scans": [{"name": s[0], "title": s[1], "axis": s[2], "values": s[3], "fixed": s[4], "weight": s[5]}
                             for s in scans]},
        "hardware": hardware.collect(),
        "libraries": info,
        "verification": compare_results(verify_records),
        "measurements": list(merged.values()),
    }
    if "paulib" in info:  # loaded from a checkout, so its version is the commit
        info["paulib"].update(version=paulib_commit(args.paulib_path), build=args.paulib_build)
    if compilers:
        info["pauliengine"]["name"] = "PauliEngine, MSVC"
        info["pauliengine_gxx"]["build"] = args.gxx_build
        payload["title"] = "PauliEngine built with MSVC and with g++, through Python (lines end at the time limit)"
    out = results / f"{stem}.json"
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return out


def count_mismatches(payload: dict) -> dict[str, list]:
    """Points whose term count differs from PauliEngine, per package."""
    out: dict[str, list] = {}
    for m in payload["measurements"]:
        ref = m.get("pauliengine_t1_result_terms")
        if ref is None or m["op"] == "string":
            continue
        for lib in payload["libraries"]:
            n = m.get(f"{lib}_t1_result_terms")
            if n is not None and n != ref:
                out.setdefault(lib, []).append((m["scan"], m["op"], m["n_terms"], m["n_qubits"], n, ref))
    return out


def print_summary(path: Path) -> None:
    from ..utils.benchmark import route_stats

    payload = json.loads(path.read_text(encoding="utf-8"))
    libraries = payload["libraries"]
    print("\nversions:")
    for lib, info in libraries.items():
        print(f"  {info['name']:26} {info.get('version')}  threads {info['threads']}  string: {info.get('string_type')}"
              f"  errors: {len(info['errors'])}")
        for e in info["errors"]:
            print(f"      {str(e)[:200]}")
    print("\nverification against PauliEngine:")
    for lib, entry in payload["verification"].items():
        print(f"  {lib:14} {entry['checked']:3} results, max deviation {entry['max_deviation']:.2e}, failures {len(entry['failures'])}")
    print("\nterm counts differing from PauliEngine:")
    for lib, rows in count_mismatches(payload).items():
        print(f"  {lib:14} {len(rows)} points, e.g. {rows[0]}")
    for threads in payload["config"]["threads"]:
        print(f"\ntime [ms] with {threads} thread(s), factor to PauliEngine in brackets")
        for m in payload["measurements"]:
            ref_key = f"pauliengine_t{threads}"
            cells = []
            for lib in libraries:
                if f"{lib}_t{threads}_times_s" in m:
                    t = route_stats(m, f"{lib}_t{threads}")[0]
                    factor = f" ({t / route_stats(m, ref_key)[0]:.2f})" if f"{ref_key}_times_s" in m else ""
                    cells.append(f"{lib}={t * 1e3:.4g}{factor}")
            print(f"{m['op']:10} {m['scan']:12} {m['n_terms']:5} {m['n_qubits']:5}  " + "  ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-root", type=Path, help="directory with one virtual environment per package")
    parser.add_argument("--paulib-path", help="directory containing the built paulib package")
    parser.add_argument("--paulib-build", help="how PauLIB was compiled, stored with the results")
    parser.add_argument("--dll-dir", help="directory of the MinGW runtime DLLs on Windows")
    parser.add_argument("--gxx-build", help="how the g++ build of PauliEngine was compiled, stored with the results")
    parser.add_argument("--results-dir", type=Path, default=RESULTS, help="directory of the result files")
    parser.add_argument("--libs", nargs="+", choices=list(LIBRARIES), default=[lib for lib in LIBRARIES if lib != "pauliengine_gxx"])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, os.cpu_count() or 1])
    parser.add_argument("--budget", type=float, default=2.0, help="target measuring time per point in seconds")
    parser.add_argument("--max-call", type=float, default=60.0, help="longest predicted call in seconds")
    parser.add_argument("--lib-timeout", type=float, default=1800.0, help="time limit per package and thread count")
    parser.add_argument("--quick", action="store_true", help="only a few small points, for a smoke test")
    parser.add_argument("--plot-only", type=Path, help="print and plot an existing result file")
    parser.add_argument("--worker", choices=list(LIBRARIES), help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        worker(args.worker, args)
        return
    path = args.plot_only or run(args)
    print_summary(path)
    from .plot_frontends import plot
    for png in plot(path):
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
