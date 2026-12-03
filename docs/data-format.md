# Data format

The release is rooted at `releases/paper-v1`. All times are seconds. Compressed CSV and JSON Lines files can be read with the Python standard library (e.g. `gzip.open(path, 'rt')`).

| File in `data/ordinary/` | Contents |
|---|---|
| `summary.json`, `summary.csv` | Workload identities, status, sample and input counts, arithmetic/geometric means, median, pooled SD, input-level SD and SEM. |
| `timings.csv.gz` | Each timed call or normalized batch; operation, route, interface, sizes, thread count, draw and repetition, batch size, runtime, task and input IDs, build fingerprint, source campaign and record digest. |
| `records.jsonl.gz` | Selected checkpoint identities, task specifications, outcomes/reasons, validation, representation, thread environment and observed affinity, where available. |
| `inputs.json` | Exact deterministic input descriptions and recorded operand hashes where available. |
| `frontend.json`, `native.json` | Route names, configured thread budgets, hardware, and build/source descriptors. |
| `extended-qubits/` | Separate 24-point PauliEngine-only study with the same sample schema, input descriptions and checkpoint metadata. |

The input ID is the digest of the deterministic recipe. The recipe includes the original seed base, draw ID, input namespace, term count, qubit count, weight, and generator kind. `tools/export_release.py` provides `reconstruct(recipe)`; the generators are also in `benchmarks/cluster/model.py` and `benchmarks/related/`. Remove metadata fields (`input_id`, `operand_sha256`, `reconstructed_sha256`) when computing the recipe digest. The archived Python 3.12 generator produces the exact input words and coefficients without materializing dense arrays for storage. For the later sparse and large-qubit campaigns, the recorded operand hash independently identifies the actual measured input. Pair-loop recipes reconstruct a list of words, not two sums. The exporter additionally reconstructed all 350 ordinary sum/string recipes and stored their content hashes. Pair-loop inputs retain exact generator recipes; there is no independent historical operand hash for every early task.

The workload key is `(interface, library, threads, scan, op, n_terms, n_qubits, weight)`. The paired operations share input IDs. A summary is complete only if the expected ten draws and ten repetitions are present. The checkpoint status distinguishes `complete`, `timeout`, `predicted_stop`, `unsupported`, `out_of_memory` and `error`; its reason gives the available detail. A missing factor cell means that at least one of the two operands of the ratio lacks a complete runtime estimate. Serial routes have no 64-thread measurement.

`figures/points/` contains the exact summary rows or factors for each figure. Incomplete rows remain available with their status. The runtime matrices divide the method mean by the PauliEngine mean at the same workload. The `M^2` guides are reference slopes. The extra ratio table uses the ratio of two means and covariance-aware paired SEM across the ten common input means.
