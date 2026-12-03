"""Runtime of the native backends of related Pauli-algebra packages, without Python.

Same operations and same terms as ``python_frontends`` (see there), but the time is taken
inside a C++, Rust or Julia program that calls the library directly. Python only writes
the input files, starts the programs and collects their results.

Each backend has its own small program in ``native/``, so that libraries cannot collide
at compile time. It reads a manifest of points and appends JSON lines, see
``native/README.md``. Every operation is built from what the library offers; where a
step such as merging is missing, the ``notes`` of the backend say so.

All C++ backends are built with the same g++ and ``-O3 -march=native``; a backend that
needs anything else states it in ``build``. PauliEngine is built a second time with MSVC
because its wheels are, and because the MSVC-only backends need that reference.

Run (from the repo root; see ``native/README.md`` for the checkouts and toolchains):

    python -m benchmarks.related.native_backends --src-root <checkouts> --work-dir <scratch> \\
        --cargo <cargo> --julia <julia>
    python -m benchmarks.related.native_backends --plot-only results/native_backends/<file>.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
from pathlib import Path

from .native_build import BACKENDS, build_backend
from .python_frontends import (
    QUICK_SCANS,
    QUICK_STRING_QUBITS,
    SCANS,
    STRING_QUBITS,
    THREAD_VARS,
    compare_results,
    operands,
    print_summary,
)

RESULTS = Path(__file__).resolve().parents[2] / "results" / "native_backends"


def write_inputs(work_dir: Path, quick: bool) -> Path:
    """Write the terms of every point and a manifest; the seeds are those of ``python_frontends``."""
    data = work_dir / ("data_quick" if quick else "data")
    data.mkdir(parents=True, exist_ok=True)
    lines = []

    def add(scan, n_terms, n_qubits, weight, growth, terms):
        file = data / f"{scan}-{n_terms}-{n_qubits}.txt"
        if not file.exists():
            a, b = terms
            rows = [f"{len(a)} {len(b)}", *(f"{s} {c!r}" for s, c in a), *(f"{s} {c!r}" for s, c in b)]
            file.write_text("\n".join(rows) + "\n", encoding="ascii")
        lines.append(f"{scan} {n_terms} {n_qubits} {-1 if weight is None else weight} {growth} {file}")

    for scan, _, axis, values, fixed, weight, growth in QUICK_SCANS if quick else SCANS:
        for value in values:
            n_terms, n_qubits = (value, fixed) if axis == "n_terms" else (fixed, value)
            add(scan, n_terms, n_qubits, weight, growth, operands(scan, n_terms, n_qubits, weight))
    for n_qubits in QUICK_STRING_QUBITS if quick else STRING_QUBITS:
        add("string", 1, n_qubits, None, 0, operands("string", 1, n_qubits, None))
    manifest = data / "manifest.txt"
    manifest.write_text("\n".join(lines) + "\n", encoding="ascii")
    return manifest


def run_backend(command: list[str], threads: int, manifest: Path, out: Path, args) -> str | None:
    env = {**os.environ, **{var: str(threads) for var in THREAD_VARS}, "JULIA_NUM_THREADS": str(threads)}
    if threads == 1:                    # Qiskit reads this one instead of the Rayon variable
        env["QISKIT_IN_PARALLEL"] = "TRUE"
    full = [*command, str(manifest), str(out), str(args.budget), str(args.max_call)]
    try:
        code = subprocess.run(full, env=env, timeout=args.lib_timeout).returncode
    except subprocess.TimeoutExpired:
        return f"stopped after {args.lib_timeout:.0f} s"
    return f"exit code {code}" if code else None


def run(args) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    stem = f"native-{dt.datetime.now():%Y%m%d-%H%M%S}"
    manifest = write_inputs(args.work_dir, args.quick)
    built = {}
    info: dict[str, dict] = {}
    for lib in args.libs:
        backend = BACKENDS[lib]
        info[lib] = {"name": backend.name, "kind": backend.kind, "threads": [], "errors": [], "stopped": []}
        try:
            built[lib] = build_backend(lib, args)
        except Exception as exc:  # noqa: BLE001 - a backend that does not build is reported, not fatal
            info[lib]["errors"].append({"where": "build", "message": str(exc)[-1500:]})
            print(f"[{lib}] build failed: {str(exc)[-400:]}", flush=True)
            continue
        info[lib].update(version=built[lib].version, build=built[lib].description)

    merged: dict[tuple, dict] = {}
    verify_records: dict[tuple, dict] = {}
    for lib, product in built.items():
        for threads in args.threads if BACKENDS[lib].threaded else args.threads[:1]:
            print(f"== {lib}, {threads} thread(s)", flush=True)
            info[lib]["threads"].append(threads)
            scratch = RESULTS / f"{stem}.{lib}.t{threads}.part"
            problem = run_backend(product.command, threads, manifest, scratch, args)
            if problem:
                info[lib]["errors"].append({"threads": threads, "message": problem})
            for line in scratch.read_text(encoding="utf-8").splitlines() if scratch.exists() else []:
                r = json.loads(line)
                if r["kind"] == "meta":
                    info[lib].update(version=r["version"] or info[lib].get("version"), string_type=r["string_type"],
                                     notes=r["notes"])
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
        "benchmark": "native_backends",
        "title": "Runtime of the native backends, without Python (lines end at the time limit)",
        "config": {"threads": args.threads, "budget_s": args.budget, "max_call_s": args.max_call,
                   "lib_timeout_s": args.lib_timeout, "quick": args.quick,
                   "scans": [{"name": s[0], "title": s[1], "axis": s[2], "values": s[3], "fixed": s[4], "weight": s[5]}
                             for s in scans]},
        "hardware": hardware.collect(),
        "libraries": info,
        "verification": compare_results(verify_records),
        "measurements": list(merged.values()),
    }
    out = RESULTS / f"{stem}.json"
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src-root", type=Path, help="directory with one checkout per backend")
    parser.add_argument("--work-dir", type=Path, help="directory for input files and build products")
    parser.add_argument("--pauliengine", type=Path, default=Path("../pauliengine"), help="PauliEngine checkout")
    parser.add_argument("--paulib", type=Path, help="PauLIB checkout (default: <src-root>/PauLIB)")
    parser.add_argument("--cargo", default="cargo", help="cargo executable")
    parser.add_argument("--julia", default="julia", help="julia executable")
    parser.add_argument("--libs", nargs="+", choices=list(BACKENDS), default=list(BACKENDS))
    parser.add_argument("--threads", type=int, nargs="+", default=[1, os.cpu_count() or 1])
    parser.add_argument("--budget", type=float, default=2.0, help="target measuring time per point in seconds")
    parser.add_argument("--max-call", type=float, default=60.0, help="longest predicted call in seconds")
    parser.add_argument("--lib-timeout", type=float, default=600.0, help="time limit per backend and thread count")
    parser.add_argument("--quick", action="store_true", help="only a few small points, for a smoke test")
    parser.add_argument("--plot-only", type=Path, help="print and plot an existing result file")
    args = parser.parse_args()

    path = args.plot_only or run(args)
    print_summary(path)
    from .plot_frontends import plot
    for png in plot(path):
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
