# Hardware and software

Measurements used AMD EPYC 7713 nodes at the University of Augsburg LiCCA cluster (Linux x86-64, Ubuntu kernel 6.8.0-117, glibc 2.39). Each node exposes 128 CPU cores on two sockets. GCC 13.3.0 compiled the native C++ programs. Early campaigns used whole-node reservations; subsequent campaigns used shared nodes with physical-core pinning. CPU placement and observed affinity are included in each available record. The final low-weight and extended-qubit campaigns used shared nodes. The measured timings can depend on node load and NUMA placement.

### 2.2 Language runtimes and dependencies

- Managed conda-forge **CPython 3.12.16**, with isolated per-package virtual environments over the managed base. Qiskit's two frontend routes share their Qiskit environment. Conflicting dependencies were isolated instead of forcing every frontend into one environment.
- Base **NumPy 2.2.6**, **SciPy 1.18.1**, **SymEngine 0.14.0**, **GMP 6.3.0**; **SymPy 1.14.0** in environments using it. A package's complete transitive dependency set is its archived `*-pip-inspect.json`/`*-pip-freeze.txt`, not merely this shortlist. For example, the Cirq comparison uses `cirq-core==1.5.0`, whereas OpenFermion's environment includes Cirq 1.7.0 and fastfermion's includes Cirq 1.6.1.
- Native C/C++ compiler: **GCC/G++ 13.3.0**, reported as `Ubuntu 13.3.0-6ubuntu2~24.04.1`. The managed dependency inventory also contains newer GCC runtime packages; a runtime package version is not the compiler version used for the native programs.
- Native Rust compiler: **rustc 1.100.0**; frozen `Cargo.lock` and `cargo build --locked --release`.
- Executing Julia: **1.12.7**, `-O3 --startup-file=no`, with a frozen project and `Manifest.toml`. The inherited manifest header says `julia_version = "1.12.1"`; that is the manifest's generating version, not the measured interpreter version. The registry command and runtime metadata identify 1.12.7.
- Dependencies and executables were prepared on the login node. Timed compute jobs used frozen environments/artifacts, without fetching or building packages over the network.

The inherited explicit conda lock is the archived `base-base-base-conda-explicit.txt` under `environments/ordinary/recorded/`; it records exact builds, including CMake 4.5.0 and nanobind 3.1.0. The inherited Rust/Julia locks are `base-base-base-Cargo.lock` and `base-base-base-Manifest.toml`. Preparation recipes are `environments/ordinary/environment.yml`, `benchmarks/cluster/setup.py`, and the source snapshots.

### 2.3 Compilation and package-specific flags

| Route/build | Actual recipe |
|---|---|
| Common native C++ harness | `g++ -std=c++20 -O3 -march=znver3 -fopenmp -DNDEBUG`, with package include/link flags |
| PauliEngine native | Common flags; `-DHAVE_SYMENGINE -DPAULIENGINE_HAS_OPENMP`; links managed SymEngine/GMP, with the managed library prefix/rpath |
| PauliEngine Python extension | Source build with system GCC/G++; Release, `CXXFLAGS/CFLAGS=-O3 -march=znver3`, OpenMP (`-fopenmp`), nanobind and the managed dependency prefix. An isolated extension was built for each selective refresh. |
| PauLIB native | Common flags **plus `-ffast-math`**, following its own build. Templates dispatched among 64/128/256/512/1024-qubit instantiations. |
| PauLIB Python extension | Source CMake Release build, GCC/G++, Python bindings on, upstream tests/benchmarks off; `CXXFLAGS/CFLAGS=-O3 -march=znver3`, with upstream OpenMP/build options |
| Stim native | `libstim` built in CMake Release with `SIMD_WIDTH=256` and `-march=znver3`; linked to the common C++ wrapper |
| Qulacs native | Core sources built with `-O3 -march=znver3 -fopenmp -DNDEBUG -D_USE_MATH_DEFINES -D_USE_SIMD`; C++17 for core C++ sources, GNU11 for C sources; common C++20 wrapper |
| fast-pauli / fastfermion native | Common C++ flags; fast-pauli uses header-only fmt (`-DFMT_HEADER_ONLY`) and mdspan |
| tket native | Common C++ flags; builds the Pauli-tensor-related sources rather than the entire compiler; links SymEngine/GMP |
| Rust native routes | Release profile, fat LTO, `codegen-units=1`, `RUSTFLAGS=-C target-cpu=znver3`; crate pins and lock retained |
| Julia native routes | Julia 1.12.7 `-O3 --project=<frozen project> --startup-file=no`; JIT preparation outside the measured calls |

Header dependencies in the native builder include Boost 1.86.0; Eigen 3.3.7 for Qulacs and 5.0.1 for tket; fmt 11.1.4; mdspan commit `b885a2c60ad42f9e1aaa0d317a38105b950cbed0`; and nlohmann/json 3.12.0.

**Frontend build qualification:** PauliEngine, PauLIB, fast-pauli, and PauliStrings.py were built from source; PauliArray was installed from its frozen source checkout. Source installations received the recorded `CXXFLAGS/CFLAGS`, but upstream build systems retain their own options. Other frontend requirements were installed as recorded in their installation logs and package inventories, commonly using released wheels. Released Python wheels retain their distribution build flags. The native and Python routes can also use different release/source artifacts of a package ([adapters](adapters.md)).

There is one measured PauliEngine GCC native route. The historical Windows `pauliengine_gxx`/MSVC compiler comparison is excluded from the Linux catalog.

## 3. Frozen comparator versions and source revisions

### 3.1 Python frontend inventory: 18 routes

`T` below is the configured thread budget. `1/16/64` means those settings were benchmarked; it does not guarantee that the arithmetic kernel exploits all of them.

| Route ID | Package/version actually measured | Source, where applicable | T |
|---|---|---|---|
| `pauliengine` | `0.1.5.dev15` / `0.1.5.dev16` / `0.1.dev198` | `bdbed35` / `fac5748` / `92882dc` | 1/16/64 |
| `paulib` | PauLIB; source identity is authoritative, no distribution version exported | `cbdf68e` | 1/16/64 |
| `qiskit_so` | Qiskit 2.6.2, `SparseObservable` | Released Python distribution | 1/16/64 |
| `qiskit_spo` | Qiskit 2.6.2, `SparsePauliOp` | Released Python distribution | 1/16/64 |
| `zixy` | 0.4.3 | Released Python distribution | 1/16/64 |
| `fast_pauli` | fast_pauli 0.0.35 | `0225a88` | 1/16/64 |
| `paulie` | PauLie / `paulie` 0.2.3 | Released Python distribution | 1 |
| `struqture` | struqture-py 2.6.0 | Released Python distribution | 1/16/64 |
| `qulacs` | 0.6.14 | Released Python distribution | 1/16/64 |
| `fastfermion` | 0.2.0 | Released Python distribution | 1/16/64 |
| `paulistrings` | PauliStrings.py / `paulistrings` 0.1.1 | `86c72af` | 1/16/64 |
| `stim` | 1.16.0 | Released Python distribution | 1/16/64 |
| `pauliarray` | 0.0.1 | `e0e245a` | 1 |
| `symmer` | 0.0.10 | Released Python distribution | 1 |
| `openfermion` | 1.8.1 | Released Python distribution | 1 |
| `pennylane` | 0.42.3 | Released Python distribution | 1 |
| `cirq` | cirq-core 1.5.0 | Released Python distribution | 1 |
| `pytket` | 2.18.5 | Released Python distribution | 1 |

### 3.2 Native inventory: 13 routes

| Route ID | Measured artifact/package | Language | T |
|---|---|---|---|
| `pauliengine` | `bdbed35` / `fac5748` / `92882dc` | C++ | 1/16/64 |
| `paulib` | `cbdf68e` | C++ | 1/16/64 |
| `stim` | `ffe0d04` | C++, sum emulation in wrapper | 1 |
| `qulacs` | `66a0aaff` | C++ | 1/16/64 |
| `fastfermion` | `2dc495d` | C++ | 1/16/64 |
| `fast_pauli` | `0225a88` | C++ | 1/16/64 |
| `tket` | `dbf6e1a49` | C++, sum emulation in wrapper | 1 |
| `zixy` | crate 0.4.3 | Rust | 1/16/64 |
| `struqture` | crate 2.6.0 | Rust | 1/16/64 |
| `qiskit_so` | Qiskit Rust core `cf8c5aedf` | Rust | 1/16/64 |
| `paulistrings_jl` | PauliStrings.jl 1.10.1 | Julia | 1 |
| `quantumclifford` | QuantumClifford.jl 0.11.8 | Julia, sum emulation in wrapper | 1 |
| `binsim` | `6fa8a4e` | Julia source, not its C++ state-application library | 1 |

The catalog marks **11 frontend and 8 native routes** for multiple thread budgets. Serial routes were not copied into the 16/64-thread data. In particular, ordinary PauliStrings.jl, QuantumClifford.jl, and BinSim were run at one thread in this campaign. The Python Stim route was included at all three budgets by the inherited catalog, but its sum loop/merge is Python code; these are not evidence of a parallel native Stim sum implementation. State-vector parallelism in a package likewise does not establish parallelism of its Pauli arithmetic.

### 3.3 Full source identifiers

These hashes identify **source-built** components; a nearby checkout is not evidence that a released Python wheel was built from that exact commit.

| Source repository | Frozen commit |
|---|---|
| `tequilahub/pauliengine`, dense/string build | `bdbed3598931eebcfaf04c3cff0c3a330c4a847e` |
| `tequilahub/pauliengine`, weight-four build | `fac574879b3d67075fb91637a3605100370a4bf5` |
| `Flousen/PauLIB` | `cbdf68e202f24e6ca23e499036f1333f2906870c` |
| `quantumlib/Stim`, native | `ffe0d043598ed5df0851a3e6b4920359a23fafbd` |
| `qulacs/qulacs`, native | `66a0aaff47f8b7f1be52fae1845a48f5ee380842` |
| `hfawzi/fastfermion`, native | `2dc495dbdeae12b08c23dd181138d1db4ef7d008` |
| `Qognitive/fast-pauli` | `0225a8839108e26d53d2eaf821263ea80f5d4872` |
| `CQCL/tket`, native | `dbf6e1a49dcb96863bbd7c877d625bc8998a5d83` |
| `Qiskit/qiskit`, native Rust core | `cf8c5aedfac79ef6c7d892bb21a24673459ee781` |
| `halili138/BinSim` | `6fa8a4ed46bcf831afed36db2e48d4942d0b0d3a` |
| `nicolasloizeau/PauliStrings.py` | `86c72afe152dac033b4409dee5634f53cc077caf` |
| `algolab-quantique/pauliarray` | `e0e245aa8c9470324f3454c9624e3412018fb106` |

Julia registry source trees are fixed by `Manifest.toml`: PauliStrings.jl 1.10.1 has `git-tree-sha1 = 80ecc963d62d97541258fbc8fcdf2fc95a2e70f7`; QuantumClifford.jl 0.11.8 has `git-tree-sha1 = 7944d3b7616353bfc02ce5b58351e2d3f7174daf`. These are tree hashes, not Git commit hashes. Rust crate checksums and resolved transitive versions are in `Cargo.lock`.


The final sparse frontend revision is `92882dcb78d9dfa504d23196f661fc230819cc96`. The native adaptive wrapper uses GCC 13.3 with `-std=c++20 -O3 -DNDEBUG -march=znver3 -fopenmp` and `PAULIENGINE_HAS_OPENMP`. The Python build uses GCC Release, `-O3 -march=znver3`, OpenMP, and package metadata `0.1.dev198`. See the recorded build JSON and implementation fingerprints.
