#!/usr/bin/env bash
set -euo pipefail
: "${PE_REPO_ROOT:?absolute repository root}" "${PE_PYTHON:?absolute Python executable}" "${PE_RUN_DIR:?absolute run directory}"
: "${SLURM_ARRAY_TASK_ID:?array index}" "${SLURM_CPUS_PER_TASK:?allocated cores}"
cd "$PE_REPO_ROOT"
export PYTHONPATH="$PE_REPO_ROOT"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK" RAYON_NUM_THREADS="$SLURM_CPUS_PER_TASK" JULIA_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_PROC_BIND=close OMP_PLACES=cores
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores --hint=nomultithread "$PE_PYTHON" -m pebench run-block --run-dir "$PE_RUN_DIR" --index "$SLURM_ARRAY_TASK_ID"
