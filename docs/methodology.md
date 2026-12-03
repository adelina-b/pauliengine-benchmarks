# Experimental methodology

## Mathematical workloads and input generation

### Objects and operation convention

For each sum point, both operands have the same requested term count:

$$A=\sum_{j=1}^{M}a_jP_j,\qquad B=\sum_{j=1}^{M}b_jQ_j.$$

The operation is the ordinary product $AB$ or the **unnormalized** commutator $[A,B]=AB-BA$, retaining all complex Pauli phases. There is no extra factor $i$, $1/2$, or trace normalization. Input coefficients are real double-precision numbers; outputs generally require complex double precision. This is a numerical-coefficient benchmark, even when a package uses a coefficient container capable of symbols.

The canonical input labels use `I/X/Y/Z`, one character per qubit. The independent reference interprets position `q` as qubit `q`. Adapters account for package label order and phase conventions. Qiskit Python labels use the rightmost character for qubit zero, with the output adapter mapping back to the common convention; the Rust Qiskit builder explicitly reverses labels. PauliStrings.py/.jl move their internal X/Z representation's Y phase into the coefficient and undo it on extraction.

### Production grids

| Scan ID | Regime | Variable | Fixed value | Operations |
|---|---|---|---|---|
| `terms_dense` | Uniform site labels from `IXYZ` | $M=10,32,100,316,1000,3162$ | $n=64$ | Product and commutator |
| `terms_local` | Exact weight four, random distinct sites | Same six $M$ values | $n=64$ | Product and commutator |
| `qubits_dense` | Uniform site labels from `IXYZ` | $n=8,16,32,64,128,256,512,1024$ | $M=316$ | Product and commutator |
| `qubits_local` | Exact weight four, random distinct sites | $n=8,16,32,64,128,256,512,1024,2048,4096$ | $M=316$ | Product and commutator |
| `string` | One random `IXYZ` word per operand; coefficient one | $n=8,64,128,256,512,1024$ | $M=1$ | Product only |

All applicable frontend/native routes use these grids, subject to explicit size/resource stops. There is **no separate single-string commutator grid** in the ordinary comparison. The `commutes_with` construction-suite workload (see [adapters](adapters.md)) is a different experiment, not a missing row of this grid.

“Dense” here means an independent uniform choice among **four** site labels, including identity: expected weight $3n/4$, not every site occupied. “Local” is the inherited scan name for **fixed Pauli weight**; its support is sampled uniformly over sites, not required to be contiguous or geometrically local.

### Exact random generation and matching

Seed base is zero, and input draw $i$ runs from 0 through 9. For ordinary arithmetic, the seed passed to Python's `random.Random` is the string:

```python
seed = f'{seed_base}:instance-{i}'
input_scan = task.get('input_scan', task['scan'])
operand_seed = f'{input_scan}-{M}-{n}-{tag}-{seed}'  # tag is 'a' or 'b'
```

`python_frontends.random_terms` then generates each operand as follows:

1. Initialize `rng = random.Random(operand_seed)` and an insertion-ordered dictionary.
2. Dense case: choose every character using `rng.choice("IXYZ")`.
3. Weight-four case: start with identities, choose four sites using `rng.sample(range(n), 4)`, then choose `X/Y/Z` independently at those sites.
4. Draw `rng.uniform(-1.0, 1.0)` and insert using `strings.setdefault(word, coefficient)` until there are exactly $M$ distinct words. A repeated candidate still consumes its coefficient draw, but preserves the first stored coefficient.

The same operands are shared across packages, Python/native routes, thread budgets, and the two sum operations. Draws of different sizes are separately seeded, not nested prefixes of a larger operand. The two operands use distinct `a`/`b` seed strings. No conditioning on a nonzero commutator is performed.

For `qubits_local`, `input_scan` is explicitly **`terms_local`**. Consequently the 64-qubit/316-term anchor uses exactly the earlier weight-four words and coefficients. Its new timings remain a separate scan/campaign measurement; it is not an additional independent set of ten inputs to pool with the old anchor. Dense term/qubit scans use different scan seed strings and do not have this matched-anchor property.

Single-string inputs use the `string` seed namespace and the same word generator with $M=1$, then replace both coefficients with one. Actual input descriptions/hashes are retained in the campaign artifacts; native executables consume the same generated labels and real coefficients via operand files.


## Timing, thread control, uncertainty, and incomplete data

### Common protocol and actual warmups

Each ordinary task isolates one interface/package/thread/input/size/operation combination in a worker process. Completed points contain **10 independently generated input pairs × 10 measured repetitions per input**. The sample order and calibrated batch sizes are retained. Repetitions reuse the same immutable operands; there is no new random input inside a timed repetition.

Operand generation, construction, imports, native process startup, input-file parsing, output term counting, reference arithmetic, and coefficient extraction for validation are outside the reported arithmetic region. Explicit simplification/merging inside the operation wrapper is timed as specified in [adapters](adapters.md). Journaling and result-file writing follow the clock stop.

| Layer | Clock and preparation | What each sample includes |
|---|---|---|
| Python frontend sums | `time.perf_counter`; **one** untimed operation, then `gc.collect()` and disable cyclic GC for the measured loop | One wrapper call, including normal CPython reference-count disposal of its unretained result; explicit adapter cleanup included. Cyclic GC is re-enabled afterward. |
| C++ sums | `std::chrono::steady_clock`; one preliminary call used for count/cost, plus one additional untimed warm call if the preliminary call is under 50 ms | One operation and result destruction; counting is outside timing. Compiler barriers prevent removing the result. |
| Rust sums | `Instant`; same preliminary-call and under-50-ms extra warm-call policy | One operation plus `drop(black_box(result))`; required input clones included where the adapter performs them |
| Julia sums | `time_ns`; compile arithmetic/count/extraction on two-term operands before full operands; BinSim uses one-term compilation warmup. Then one preliminary full call, plus another if under 50 ms. | One operation, with normal Julia GC behavior; no forced per-sample collection or disabling of GC. Result reclamation is not synchronized to each call. |
| Construction/pair loops | Python measurement wrapper, one warmup and the same cyclic-GC handling | Full construction or full pair loop; list destruction excluded for construction only |

The preliminary native call is excluded from the ten reported samples when fixed repetitions are requested. Julia's collection policy and Python/C++/Rust disposal policy are a cross-language limitation, not identical memory-management semantics.

### Calibrated single-string products

Very short products are measured in batches. Each input chooses a power-of-four batch size by trial until the batch lasts roughly at least 1 ms or reaches its safety bound. Ten batch measurements are then divided by the batch size to obtain seconds per product. Python calibration caps at `1,048,576`; C++/Rust/Julia stop after the batch exceeds `2^24` or reaches the time target. These are batch averages, **not ten individually clocked nanosecond calls**, and their physical product count can greatly exceed 100 per point.

Python, C++, and Rust repeat the product on the same two operands; their loops and disposal/barrier overhead are retained. Julia's protected batch loop chains results, `x = product(x, b)`, beginning at `a`, to prevent optimization from hoisting/eliminating an immutable pure product. For Pauli words, repeated multiplication preserves the register size but changes the intermediate word/phase. This anti-optimization strategy is a real workload difference from repeating `product(a,b)` and should be disclosed in a cross-language single-string interpretation.

### Thread environment and affinity

For configured budget $T\in\{1,16,64\}$, the worker environment sets:

```text
OMP_NUM_THREADS=T
RAYON_NUM_THREADS=T
OPENBLAS_NUM_THREADS=T
MKL_NUM_THREADS=T
NUMEXPR_NUM_THREADS=T
JULIA_NUM_THREADS=T
OMP_PROC_BIND=close
OMP_PLACES=cores
```

For $T=1$, `QISKIT_IN_PARALLEL=TRUE` suppresses nested Qiskit parallel selection; this override is removed for larger budgets. These are caps/runtime settings, not evidence of useful parallel work. The ordinary runner does not impose a global `NUMBA_NUM_THREADS` setting.

Slurm launches one timed worker with core binding. The Python worker restricts its allowed mask to exactly $T$ exposed CPUs; inherited affinity is used by child native executables. The extended workflow verifies distinct physical `(socket,core)` pairs and records the mask/topology. OpenMP can bind the main thread to a narrower place afterward; initial task affinity and final main-thread affinity are separate observations. An end-of-process OS thread count is not a measurement of peak arithmetic concurrency or achieved CPU utilization.

Comparisons are reported separately for Python frontend, native backend, and Python pair-loop layers. Identical inputs do not make a Python dispatch/loop comparison equivalent to a native call. Serial-only catalog routes have only measured $T=1$ data; an unavailable 64-thread curve is not a copied one-thread curve.

### Statistics and error bars

For input $i$ and repetition $r$, let $t_{ir}$ denote seconds per sum call or per calibrated string product, and let $\bar t_i=\frac1{10}\sum_{r=1}^{10}t_{ir}$. A complete point reports:

$$\bar t=\frac1{10}\sum_{i=1}^{10}\bar t_i,\qquad
s_{\mathrm{input}}=\sqrt{\frac1{9}\sum_{i=1}^{10}(\bar t_i-\bar t)^2},\qquad
\mathrm{SEM}=\frac{s_{\mathrm{input}}}{\sqrt{10}}.$$

The exports also contain the median, geometric mean, and sample SD of pooled repetition timings. `input_mean_stdev_s` and `input_mean_sem_s` are the input-level SD/SEM; `stdev_s` is the pooled timing SD. The chosen runtime error bars are **mean ± input-level SEM**. They are not pooled SD divided by $\sqrt{100}$, not confidence intervals, and not bounds on node/placement/systematic error. No best-of-three or minimum selection is used for the reported mean.

These ten random inputs are independent generator draws, but timings can share an allocation and background conditions. Thus input-level SEM describes variation among observed input means; it does not establish independence of all timing noise. For partial exports the same fields can be computed from available groups, but such a point must remain labelled incomplete, not a completed 100-sample estimate.

### Limits, checkpoints, and validation

- **Arithmetic watchdog:** 60 seconds without progress between arithmetic start/sample records; slow warmups/calibration are bounded too. This is a watchdog around the harness stages, not a precise in-kernel interrupt at exactly 60.000 seconds.
- **Untimed allowance:** 600 seconds without progress during startup, construction, counting, or validation stages. A native program's initial preparation before its arithmetic journal is covered by startup allowance; later native internals without stage messages can still fall under the last journalled phase.
- **Memory:** 96-GiB worker address-space limit in the original campaign; 6 GiB in the later low-weight replacements and 3/6/10 GiB in the extended-qubit supplement; allocation failures and scheduler/process termination are retained with recorded diagnostics. An unclassified kill is not a measured memory requirement.
- **Original three sum scans:** a timeout can stop later sizes of the same route/thread/draw/scan/operation. A completed point can predict a stop when its upper-middle repetition time multiplied by the scan growth factor exceeds 60 seconds (10 for term scans, 2 for dense-qubit scans). These are **predicted stops**, not measured runtimes at skipped sizes.
- **New `qubits_local` scan:** `independent_sizes=True`, so every allowed size is attempted independently. A smaller-size timeout does not predict a larger-size stop, because support overlap can decrease with qubit count.
- Checkpoint statuses distinguish `complete`, `unsupported`, `timeout`, `predicted_stop`, `out_of_memory`, and `error`. Partial samples survive interruption in a flushed journal. A resumed task checks its configuration/build fingerprint; interrupted attempts are archived rather than silently appended into a new set of repetitions.
- A complete summary point requires all ten matching inputs with ten valid samples each. Unsupported/cutoff points remain in the selection, and absence of a curve beyond a limit is not a claim of infinite runtime or a numerical speedup.

Correctness checks use an **independent sitewise Pauli multiplication table**, including `XY=iZ`, reverse-order signs, identities, and cancellation. Result extraction combines equivalent words and compares the full complex coefficient map, not just output labels or stored counts. Ordinary reference maps and native verification serialization omit coefficients of magnitude at most `1e-12`; the accepted maximum absolute coefficient difference is `1e-10`, without a relative rescaling in this ordinary checker.

Pilots cover both operations, interfaces/thread settings, identity/phase/cancellation/zero cases, and packed boundaries such as 128/129, 256/257, and 512/513 qubits. PauliEngine stress pilots add larger inputs that exercise its nontrivial kernels. Full coefficient checks on ordinary production points normally apply up to 100 terms, and to all single-string products. Frontend/C++ harnesses also honor selected per-task larger verification overrides; inherited Rust/Julia harnesses retain their 100-term threshold. **Do not claim independent full-reference evaluation of every large production point.** Larger measurements rely on the passed adapter/kernel pilots and recorded checks applicable to that point.


The final extended-qubit supplement runs only PauliEngine Python frontends at one thread and 316 terms per operand. Dense inputs extend from 2,048 to 131,072 qubits and weight-four inputs from 8,192 to 131,072. Both operations use revision `92882dc` and the established ten-by-ten design. These points are separate from the common comparator grids.
