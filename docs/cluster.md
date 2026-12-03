# Optional cluster execution

Prepare the pinned software and replay manifest before submitting jobs. Run a small pilot first and inspect the arithmetic validation, elapsed time, memory use, and affinity. Use shared-node jobs and request only the physical cores used by the timed process. The template runs one worker per allocation; it never submits a job automatically.

From the repository root on the cluster login node, with the prepared environment and a validated production manifest:

```sh
export PE_REPO_ROOT="$PWD"
export PE_PYTHON="$(command -v python)"
export PE_RUN_DIR="$PWD/work/production"
export PE_WORKER_MEMORY_GIB=6
export PE_ACCOUNT=your-approved-account
export PE_PARTITION=your-approved-partition
# Example: two one-core pilot blocks; adjust memory and walltime after the pilot.
sbatch --account="$PE_ACCOUNT" --partition="$PE_PARTITION" \
  --ntasks=1 --cpus-per-task=1 --hint=nomultithread --mem=8G --time=01:00:00 \
  --array=0-1%2 --export=ALL cluster/templates/worker.sh
```

For production, set the array bound to the manifest block count minus one and match `--cpus-per-task` to the thread budget of that manifest. Use separate arrays for different thread budgets and memory requirements. The worker checks manifest/registry hashes, reuses only valid checkpoints, and records the watchdog outcome. `squeue` reports live jobs; `sacct` reports completed jobs and peak RSS. For recovery resubmit missing block indices with the unchanged manifest and registry.

Aggregate on completion with `python -m pebench aggregate --run-dir "$PE_RUN_DIR"`. Inspect the validation report and record status counts before packaging with `python -m benchmarks.cluster.archive package --run-dir "$PE_RUN_DIR" --destination /path/to/backed-up/results`. Copy the archive and checksum with `rsync`; use `benchmarks.cluster.archive import` on the local machine. Render plots locally.
