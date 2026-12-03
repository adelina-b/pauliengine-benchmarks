# Reproducing the experiments

The root README describes figure regeneration and the smoke experiment. The smoke profile uses a released PauliEngine build for a small correctness and timing example; its output is independent of the archived measurements.

The measured environment was Linux x86-64 with Python 3.12 and GCC 13.3. See [hardware](hardware.md), [recorded locks](../environments/ordinary/recorded/), and [source pins](../experiments/ordinary/source-pins.json). The source pins select the final sparse revision; for an earlier PauliEngine point, copy the pin file and change that entry to the revision in the build catalog. Use a separate preparation directory per revision. The recorded locks preserve exact package inventories; local source-install references in these inventories have been normalized. Install source-built packages from their recorded full commits rather than from those local paths.

For Linux preparation, install the recorded base conda environment, activate it, and configure the build tools. Example for the latest frontend PauliEngine revision:

```sh
micromamba create -n pebench -f environments/ordinary/environment.yml
micromamba activate pebench
export PE_BENCH_ROOT="$PWD/work/prep-sparse"
export PE_BENCH_ARCH=znver3  # EPYC 7713, change for a different CPU
export PE_NATIVE_PREFIX="$CONDA_PREFIX"
export PE_ADAPTIVE_NATIVE=1
python -m benchmarks.cluster.setup --source-pins experiments/ordinary/source-pins.json --only frontend:pauliengine
python -m pebench prepare-replay --registry "$PE_BENCH_ROOT/provenance/registry.json" --interface frontend --library pauliengine --threads 1 --scan terms_local --n-terms 10 --op commutator --limit 2 --out work/pilot
python -m pebench run-block --run-dir work/pilot --index 0
python -m pebench run-block --run-dir work/pilot --index 1
```

The replay manifest retains each selected task's original input configuration and records the new implementation fingerprint. The example is a limited resource check; select the relevant operation/size records for scientific validation as well. Inspect the returned statuses and reference checks before beginning production. Use `--implementation HASH` to select the recorded build variant, or omit `--limit` to enumerate the full selected route. Use `--extended-qubits` for the additional PauliEngine sweep. Run each manifest block once, then `python -m pebench aggregate --run-dir work/production`. The ordinary replay command preserves the source task configurations; for exact historical timing semantics use the appropriate source snapshot and measured build, including the legacy versus adaptive native wrapper. Rebuilt results retain distinct provenance. The recipe is provided for reproducibility; the full matrix of third-party native builds has not been rebuilt on this local machine.

Use the preparation script on a login node or local build machine. It clones pinned public source repositories, prepares isolated Python environments, and can compile native adapters with `--only native:NAME`. Provide a Julia executable with `--julia` for Julia routes. Rust and Julia lockfiles are included; compare actual rebuilt dependencies and executable fingerprints with recorded identities. Full rebuilds require package-specific system dependencies and can differ from the measured binary. Use `PE_ADAPTIVE_NATIVE=0` for the older bit-vector native PauliEngine route.

The archived records provide per-input verification evidence, including complete coefficient checks and selected-coefficient checks. The independent multiplication table and sparse reference are in `benchmarks/cluster/model.py` and `benchmarks/cluster/sparse_refresh.py`. The large-qubit reference uses Python integer Pauli phases and independent coefficient hash joins. No matrix expansion is necessary for the largest system sizes.

The public smoke commands passed with PauliEngine 0.1.4. A separate local replay test regenerated two archived dense commutator inputs and checked their numerical outputs. The same released version failed the representation check for the adaptive sparse tasks, as expected for a different build. Reproduce those tasks with the recorded sparse revision, not the smoke dependency.
