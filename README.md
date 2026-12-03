# PauliEngine benchmarks

This repository contains the runtime benchmarks for [PauliEngine](https://github.com/tequilahub/pauliengine). We compare products and commutators of ordinary Pauli sums through Python frontends and native C++, Rust, and Julia interfaces. We also compare single-string products.

The data comprise the measured calls, input specifications, incomplete cases, and build provenance. Every complete runtime estimate uses ten independent input draws and ten measured repetitions per draw. Error bars denote the standard error across input means.

<p align="center"><img src="releases/paper-v1/figures/main/frontend-multiplication-t1.png" width="800" alt="One-thread frontend multiplication runtimes for dense and weight-four Pauli sums"></p>

## Figures and data

The [figure index](docs/paper-map.md) links to the eleven full-width runtime figures in PDF, SVG, and PNG format. The [release data](releases/paper-v1/data/ordinary/) include the 1-, 16-, and 64-thread measurements, construction and pair-loop data, and an additional one-thread PauliEngine sweep through 131,072 qubits. Figure grids and runtime factors use the common comparator sizes.

The [methodology](docs/methodology.md) defines the workloads, timing regions, and statistics. The [adapter tables](docs/adapters.md) specify the actual classes and operations used for each package. [Hardware and dependencies](docs/hardware.md), [provenance](docs/provenance.md), and [limitations](docs/limitations.md) record the measured configurations and scope of the comparisons.

## Reproduce the figures

Run the following commands from the repository root with Python 3.12:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]'
python -m pebench verify-data
python -m pebench list-figures
python -m pebench render --all --out build/figures
python -m pebench render-tables --out build/tables
```

The renderer uses the distributed data. It requires no benchmark packages, compilers, or cluster access. Distributed figures use Palatino; regeneration uses DejaVu Serif by default. Supply an installed Palatino collection with `--font-collection /path/to/Palatino.ttc` to reproduce the original typography.

To regenerate a single figure:

```sh
python -m pebench render --figure frontend-multiplication-t1 --out build/figures
```

## Run a small experiment

```sh
python -m pip install -e '.[smoke]'
python -m pebench validate --profile smoke --out work/validation
python -m pebench run --experiment ordinary --profile smoke --out work/example
```

These commands check products and commutators against an independent Pauli multiplication table. They measure a small local example with the installed package version. See [reproducibility](docs/reproducibility.md) for frozen builds and full experiment replay, and [cluster execution](docs/cluster.md) for optional Slurm scripts. Rerun durations depend on hardware and system load.

## Citation and licenses

If you use these benchmarks or data, please cite the [PauliEngine paper](https://arxiv.org/abs/2601.02233) and specify the revision of this repository.

```bibtex
@misc{Mueller2026PauliEngine,
  author        = {M{\"u}ller, Leon and B{\"a}rligea, Adelina and Knapp, Alexander and Kottmann, Jakob S.},
  title         = {{PauliEngine 1.0}: A High-Performance Backend for Quantum Operator Algebra},
  year          = {2026},
  eprint        = {2601.02233},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.2601.02233},
  url           = {https://arxiv.org/abs/2601.02233}
}
```

The benchmark implementation retains its [MIT license](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) and [data licensing](DATA_LICENSE.md).
