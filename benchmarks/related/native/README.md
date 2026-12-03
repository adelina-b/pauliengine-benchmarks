# Native backends

One small program per backend for `related/native_backends.py`. Each calls its library
directly, in C++, Rust or Julia, and takes its own time.

## Protocol

A program gets four arguments: manifest, output file, budget and longest predicted call,
both in seconds. The thread count comes from `OMP_NUM_THREADS`, `RAYON_NUM_THREADS` or
`JULIA_NUM_THREADS`.

Each manifest line is `scan n_terms n_qubits weight growth file`, with weight -1 for dense
strings. A file starts with the sizes of the two operands, followed by one `label coeff` per
line. A label holds one letter per qubit, starting at qubit 0.

The program appends JSON lines to the output file, of the same kinds as the workers of
`python_frontends`: `meta`, `time` (raw samples), `stopped`, `verify` and `error`.

* Up to 100 terms and with one thread, the full result is written and compared with PauliEngine.
* A sum sample includes freeing the result. Julia frees it later, in its collector, which
  still runs during the measurement.
* Building the operands is not timed.

## What is needed

Checkouts in one directory, named as their repositories:
`Stim`, `qulacs`, `fastfermion`, `fast-pauli`, `tket`, `qiskit`, `BinSim`; PauLIB as `PauLIB` or
with `--paulib`.

Toolchains and dependencies:

* g++ with OpenMP, CMake and Ninja.
* MSVC for the second PauliEngine build, whose path is `VCVARS` in `native_build.py`.
* SymEngine 0.14 and GMP in the Conan cache, for gcc and for MSVC. PauliEngine's own build
  installs them for its compiler.
* Rust through `--cargo` and Julia through `--julia`. `native/julia/Manifest.toml` pins the
  Julia packages.
* Header-only dependencies (Eigen, Boost, fmt, mdspan, nlohmann/json) are fetched into the
  work directory on the first build.

## Notes per backend

* **PauLIB** gets `-ffast-math` because its own build sets it. The others do not.
* **PauliEngine, MSVC** is the compiler of the wheels. Comparing it with the g++ row shows the
  effect of the compiler alone.
* **g++ on Windows:** an OpenMP region costs about 6 µs with libgomp, even when it stays on one
  thread. PauliEngine without `-fopenmp` matches MSVC at 10 terms, so the g++ row is slow there
  because of this.
* **fast-pauli, Qulacs:** they do not drop or fully merge cancelled terms, so their term counts
  differ. Their results agree with PauliEngine after summing up.
* **Stim, tket, QuantumClifford.jl, sums emulated:** none of them has sums of strings. The
  benchmark emulates them as an array of strings and an array of coefficients (tket keeps
  the coefficient in the tensor): the package forms every product, and equal strings are
  merged by the benchmark, by sorting in `cpp/stim.cpp` and `cpp/tket.cpp` and in a Dict in
  `julia/quantumclifford.jl`. The merge is not part of these packages, so their sum timings
  measure the package's string product plus this emulation. The Python frontend emulates
  Stim's sums the same way, with lists and a dict.
* **fastfermion** has a compile-time limit of 128 qubits.
* **BinSim** has no license file. The program here only calls it from a separate checkout, and
  no BinSim code is stored in this repo. Ask its authors before publishing `julia/binsim.jl`.
