"""Protocol of QPauLie/paulistring-comparison, with PauliEngine's unweighted strings added.

https://github.com/QPauLie/paulistring-comparison builds 1000 random dense Pauli strings
from text and then walks over all pairs in a Python loop. Every routine in ADAPTERS repeats
the one of that repository; ``unweighted`` is the ``pauliengine`` adapter without the
coefficient, so the two can be compared directly. The ``*_dense`` routes pass the text
to PauliEngine as it is instead of building the dict of that adapter.

The build of PauliEngine is split up as well: BUILD_PARTS shows how much of it is the Python
dict the adapter creates, and what other inputs cost.

Every package runs in its own process and virtual environment. PauLie needs Python >= 3.12.

Run (from the repo root):

    python -m benchmarks.related.paulistring_comparison --env-root <envs>
    python -m benchmarks.related.paulistring_comparison --plot-only results/paulistring_comparison/<file>.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import statistics
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results" / "paulistring_comparison"
OPERATIONS = ("build", "commutes_with", "multiply")
QUBITS = [10, 100, 1000, 3000, 6000, 8000, 10000, 12000]
QUICK_QUBITS = [10, 100]
LENGTH = 1000
SOURCE = "QPauLie/paulistring-comparison c4a54fe"


def random_strings(attempt: int, n_qubits: int, length: int) -> list[str]:
    """The strings of one attempt: the same for every package."""
    rng = random.Random(f"paulistring-comparison-{attempt}-{n_qubits}")
    return ["".join(rng.choice("IXYZ") for _ in range(n_qubits)) for _ in range(length)]


def adapter_pauliengine():
    import pauliengine as pe

    def build(strings):
        result = []
        for s in strings:
            result.append(pe.PauliString(1.0, {i: op for i, op in enumerate(s) if op != "I"}))
        return result

    def commutes(g):
        for a, b in combinations(g, r=2):
            a.commutator(b)

    def multiply(g):
        for a, b in combinations(g, r=2):
            (a * b).naked()

    return build, commutes, multiply


def adapter_unweighted():
    import pauliengine as pe

    def build(strings):
        result = []
        for s in strings:
            result.append(pe.PauliString({i: op for i, op in enumerate(s) if op != "I"}))
        return result

    def commutes(g):
        for a, b in combinations(g, r=2):
            a.commutator(b)

    def multiply(g):
        for a, b in combinations(g, r=2):
            (a * b).naked()

    return build, commutes, multiply


def adapter_pauliengine_dense():
    import pauliengine as pe

    def build(strings):
        return [pe.PauliString(1.0, s) for s in strings]

    return build, adapter_pauliengine()[1], adapter_pauliengine()[2]


def adapter_unweighted_dense():
    import pauliengine as pe

    def build(strings):
        return [pe.PauliString(s) for s in strings]

    return build, adapter_unweighted()[1], adapter_unweighted()[2]


def adapter_stim():
    import stim

    def build(strings):
        return [stim.PauliString(s) for s in strings]

    def commutes(g):
        for a, b in combinations(g, r=2):
            a.commutes(b)

    def multiply(g):
        for a, b in combinations(g, r=2):
            a * b

    return build, commutes, multiply


def adapter_pauliarray():
    from pauliarray.pauli.pauli_array import PauliArray

    def build(strings):
        return [PauliArray.from_labels(s) for s in strings]

    def commutes(g):
        for a, b in combinations(g, r=2):
            a.commute_with(b)

    def multiply(g):
        for a, b in combinations(g, r=2):
            a.compose_pauli_array(b)  # operator product; differs from the historical tensor-product protocol

    return build, commutes, multiply


def adapter_paulie():
    from paulie import get_pauli_string

    def build(strings):
        return [get_pauli_string(s) for s in strings]

    def commutes(g):
        for a, b in combinations(g, r=2):
            a.commutes_with(b)

    def multiply(g):
        for a, b in combinations(g, r=2):
            a @ b  # the operator without its phase, which sign(b) would give

    return build, commutes, multiply


# name: adapter, environment (None: the Python that starts the benchmark), attempts, label
ADAPTERS = {
    "pauliengine": (adapter_pauliengine, None, 20, "PauliEngine, PauliString"),
    "unweighted": (adapter_unweighted, None, 20, "PauliEngine, no coefficient"),
    "pauliengine_dense": (adapter_pauliengine_dense, None, 20, "PauliEngine, PauliString from dense text"),
    "unweighted_dense": (adapter_unweighted_dense, None, 20, "PauliEngine, no coefficient from dense text"),
    "stim": (adapter_stim, "stim", 20, "Stim"),
    "pauliarray": (adapter_pauliarray, "pauliarray", 5, "PauliArray"),
    "paulie": (adapter_paulie, "paulie", 5, "PauLie"),
}


def build_parts():
    """Ways to build the strings of PauliEngine, and other single operations on them."""
    import pauliengine as pe

    def as_dict(s):
        return {i: op for i, op in enumerate(s) if op != "I"}

    def parts_of_build():
        return {
            "dict only (no PauliEngine)": lambda strings: [as_dict(s) for s in strings],
            "coefficient, dict": lambda strings: [pe.PauliString(1.0, as_dict(s)) for s in strings],
            "coefficient, dense text": lambda strings: [pe.PauliString(1.0, s) for s in strings],
            "no coefficient, dict": lambda strings: [pe.PauliString(as_dict(s)) for s in strings],
            "no coefficient, dense text": lambda strings: [pe.PauliString(s) for s in strings],
            "no coefficient, pairs": lambda strings: [
                pe.PauliString([(op, i) for i, op in enumerate(s) if op != "I"]) for s in strings
            ],
            "no coefficient, sparse text": lambda strings: [
                pe.PauliString(" ".join(f"{op}{i}" for i, op in enumerate(s) if op != "I")) for s in strings
            ],
        }

    def unweighted_commutes(g):
        for a, b in combinations(g, r=2):
            a.commutes(b)

    def unweighted_product(g):
        for a, b in combinations(g, r=2):
            a * b

    def weighted_product(g):
        for a, b in combinations(g, r=2):
            a * b

    extras = {
        "no coefficient, commutes()": ("unweighted", unweighted_commutes),
        "no coefficient, a * b without naked()": ("unweighted", unweighted_product),
        "PauliString, a * b without naked()": ("weighted", weighted_product),
    }
    return parts_of_build(), extras, as_dict


def worker(lib: str, qubits: list[int], attempts: int, length: int, out: Path) -> None:
    def emit(record: dict) -> None:
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    build, commutes, multiply = ADAPTERS[lib][0]()
    # The order of the source repository: every size within an attempt.
    for attempt in range(attempts):
        for n in qubits:
            strings = random_strings(attempt, n, length)
            start = time.perf_counter()
            g = build(strings)
            t_build = time.perf_counter() - start
            assert len(g) == length
            start = time.perf_counter()
            commutes(g)
            t_commutes = time.perf_counter() - start
            start = time.perf_counter()
            multiply(g)
            t_multiply = time.perf_counter() - start
            for op, t in zip(OPERATIONS, (t_build, t_commutes, t_multiply)):
                emit({"route": lib, "op": op, "n_qubits": n, "attempt": attempt, "time_s": t})
            del g
            print(f"[{lib}] attempt {attempt} qubits {n}: {t_build:.4f} {t_commutes:.4f} {t_multiply:.4f}", flush=True)


def worker_parts(qubits: list[int], attempts: int, length: int, out: Path) -> None:
    import pauliengine as pe

    def emit(record: dict) -> None:
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    parts, extras, as_dict = build_parts()
    for attempt in range(attempts):
        for n in qubits:
            strings = random_strings(attempt, n, length)
            for name, f in parts.items():
                start = time.perf_counter()
                result = f(strings)
                emit({"route": name, "op": "build_parts", "n_qubits": n, "attempt": attempt,
                      "time_s": time.perf_counter() - start})
                del result
            words = [pe.PauliString(s) for s in strings]
            weighted = [pe.PauliString(1.0, as_dict(s)) for s in strings]
            for name, (kind, f) in extras.items():
                start = time.perf_counter()
                f(words if kind == "unweighted" else weighted)
                emit({"route": name, "op": "extra", "n_qubits": n, "attempt": attempt,
                      "time_s": time.perf_counter() - start})
            print(f"[parts] attempt {attempt} qubits {n}", flush=True)


def environment_python(env: str | None, env_root: Path | None) -> str:
    if env and env_root:
        directory = env_root / env
        for candidate in (directory / "Scripts" / "python.exe", directory / "bin" / "python"):
            if candidate.exists():
                return str(candidate)
    return sys.executable


def run(args) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = f"comparison-{dt.datetime.now():%Y%m%d-%H%M%S}"
    qubits = QUICK_QUBITS if args.quick else QUBITS
    length = 50 if args.quick else LENGTH
    records: list[dict] = []
    jobs = [(lib, ADAPTERS[lib][1], 1 if args.quick else ADAPTERS[lib][2]) for lib in args.libs]
    if "pauliengine" in args.libs:
        jobs.append(("parts", None, 1 if args.quick else 5))
    versions: dict[str, str | None] = {}
    for lib, env, attempts in jobs:
        scratch = RESULTS / f"{stem}.{lib}.part"
        python = environment_python(env, args.env_root)
        command = [python, str(Path(__file__).resolve()), "--worker", lib, "--out", str(scratch),
                   "--attempts", str(attempts), "--length", str(length), "--qubits", *map(str, qubits)]
        print(f"=== {lib}, {attempts} attempts", flush=True)
        subprocess.run(command, check=True)
        records += [json.loads(line) for line in scratch.read_text(encoding="utf-8").splitlines()]
        scratch.unlink()
        if lib != "parts":
            package = "pauliengine" if lib.startswith(("pauliengine", "unweighted")) else {"stim": "stim", "paulie": "paulie"}.get(lib)
            if package:
                probe = f"import importlib.metadata as m; print(m.version('{package}'))"
                versions[lib] = subprocess.run([python, "-c", probe], capture_output=True, text=True).stdout.strip() or None

    from ..utils import hardware
    payload = {
        "schema_version": 1,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "benchmark": "paulistring_comparison",
        "source": SOURCE,
        "config": {"qubits": qubits, "length": length, "quick": args.quick,
                   "attempts": {lib: attempts for lib, _, attempts in jobs}},
        "versions": versions,
        "hardware": hardware.collect(),
        "measurements": records,
    }
    out = RESULTS / f"{stem}.json"
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {out}", flush=True)
    return out


def medians(payload: dict) -> dict[tuple[str, str, int], float]:
    samples: dict[tuple[str, str, int], list[float]] = {}
    for m in payload["measurements"]:
        samples.setdefault((m["op"], m["route"], m["n_qubits"]), []).append(m["time_s"])
    return {k: statistics.median(v) for k, v in samples.items()}


def print_summary(payload: dict) -> None:
    med = medians(payload)
    qubits = payload["config"]["qubits"]
    routes = [r for r in ADAPTERS if any(k[1] == r for k in med)]
    for op in OPERATIONS:
        print(f"\n{op}: median time [s], then no coefficient relative to PauliString")
        print(f"{'qubits':>7} " + " ".join(f"{r:>18}" for r in routes) + f" {'ratio':>7}")
        for n in qubits:
            row = " ".join(f"{med.get((op, r, n), float('nan')):18.4f}" for r in routes)
            ratio = med.get((op, "unweighted", n), float("nan")) / med.get((op, "pauliengine", n), float("nan"))
            print(f"{n:7d} {row} {ratio:7.2f}")
    for op in ("build_parts", "extra"):
        names = sorted({k[1] for k in med if k[0] == op}, key=lambda r: med[(op, r, qubits[-1])])
        if names:
            print(f"\n{op}: median time [s]")
            for name in names:
                print(f"{name:38} " + " ".join(f"{n}={med[(op, name, n)]:.4f}" for n in qubits))


def plot(path: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..utils import hardware

    payload = json.loads(path.read_text(encoding="utf-8"))
    med = medians(payload)
    qubits = payload["config"]["qubits"]
    footer = f"{hardware.short_label(payload['hardware'])} | protocol of {payload['source']}"
    # only PauliEngine is in colour: its unweighted strings in a lighter blue, other packages grey
    blue, light_blue, gray, ink, muted, surface = "#2a78d6", "#86b6ee", "#b4b2aa", "#0b0b0b", "#52514e", "#fcfcfb"
    style = {"pauliengine": (blue, 2.2, "coefficient"), "unweighted": (light_blue, 2.2, "no coefficient"),
             "stim": (gray, 1.6, "Stim"), "pauliarray": (gray, 1.6, "PauliArray"), "paulie": (gray, 1.6, "PauLie")}
    dense = {"pauliengine_dense": (blue, "coefficient, dense"), "unweighted_dense": (light_blue, "no coefficient, dense")}

    def spread_labels(ax, ends, min_ratio):
        """Keep end labels apart on the log axis, without changing their order."""
        placed: list[float] = []
        for y, text, color, weight in sorted(ends):
            position = max(y, placed[-1] * min_ratio) if placed else y
            placed.append(position)
            ax.annotate(text, (qubits[-1], y), xytext=(qubits[-1] * 1.05, position), va="center", fontsize=9,
                        color=color, fontweight=weight, annotation_clip=False,
                        arrowprops={"arrowstyle": "-", "color": "#d9d8d2", "lw": 0.6, "shrinkA": 0, "shrinkB": 1})

    def finish(ax, title, xlabel=True):
        ax.set_facecolor(surface)
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_xlim(qubits[0] * 0.8, qubits[-1] * 1.05)
        ax.set_title(title, fontsize=11, color=ink)
        ax.grid(True, which="major", color="#e7e6e1", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(gray)
        ax.tick_params(colors=muted)
        if xlabel:
            ax.set_xlabel("number of qubits", color=muted)

    written = []
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), facecolor=surface)
    for ax, op in zip(axes, OPERATIONS):
        ends = []
        for route, (color, width, label) in style.items():
            ys = [med.get((op, route, n)) for n in qubits]
            if ys[0] is None:
                continue
            ax.plot(qubits, ys, "-o", color=color, lw=width, ms=4, zorder=3 if color != gray else 2)
            ends.append((ys[-1], label, ink if color != gray else muted, "bold" if color != gray else "normal"))
        if op == "build":  # the strings are the same, so only the build depends on the input
            for route, (color, label) in dense.items():
                ys = [med.get((op, route, n)) for n in qubits]
                if ys[0] is not None:
                    ax.plot(qubits, ys, "--o", color=color, lw=2.2, ms=4, zorder=3)
                    ends.append((ys[-1], label, ink, "bold"))
        finish(ax, f"{op}, {payload['config']['length']} strings")
        spread_labels(ax, ends, 1.38 if op == "build" else 1.2)
    axes[0].set_ylabel("median time [s]", color=muted)
    fig.subplots_adjust(left=0.05, right=0.93, wspace=0.42, top=0.9, bottom=0.17)
    fig.text(0.5, 0.02, footer, ha="center", fontsize=9, color=muted)
    out = path.with_name(f"{path.stem}-operations.png")
    fig.savefig(out, dpi=150, facecolor=surface)
    plt.close(fig)
    written.append(out)

    names = sorted({k[1] for k in med if k[0] == "build_parts"}, key=lambda r: med[("build_parts", r, qubits[-1])])
    if names:
        fig, ax = plt.subplots(figsize=(10, 5.8), facecolor=surface)
        ends = []
        for name in names:
            highlighted = {"coefficient, dict": blue, "no coefficient, dict": light_blue,
                           "coefficient, dense text": blue, "no coefficient, dense text": light_blue}.get(name)
            ys = [med[("build_parts", name, n)] for n in qubits]
            ax.plot(qubits, ys, "--o" if "dense" in name else "-o", color=highlighted or gray,
                    lw=2.2 if highlighted else 1.6, ms=4, zorder=3 if highlighted else 2)
            ends.append((ys[-1], name, ink if highlighted else muted, "bold" if highlighted else "normal"))
        stim = [med.get(("build", "stim", n)) for n in qubits]
        if stim[0] is not None:
            ax.plot(qubits, stim, "--", color=gray, lw=1.6, zorder=2)
            ends.append((stim[-1], "Stim, dense text", muted, "normal"))
        finish(ax, f"Ways to build {payload['config']['length']} strings")
        spread_labels(ax, ends, 1.38)
        ax.set_ylabel("median time [s]", color=muted)
        fig.subplots_adjust(left=0.08, right=0.72, top=0.93, bottom=0.14)
        fig.text(0.5, 0.02, footer, ha="center", fontsize=9, color=muted)
        out = path.with_name(f"{path.stem}-build.png")
        fig.savefig(out, dpi=150, facecolor=surface)
        plt.close(fig)
        written.append(out)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(prog="benchmarks.related.paulistring_comparison", description=__doc__)
    parser.add_argument("--env-root", type=Path, help="directory with one virtual environment per package")
    parser.add_argument("--libs", nargs="+", default=list(ADAPTERS), choices=list(ADAPTERS))
    parser.add_argument("--quick", action="store_true", help="smoke test: small sizes, one attempt")
    parser.add_argument("--plot-only", type=Path, help="redraw the figures of a result file")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--attempts", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--length", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--qubits", nargs="+", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker == "parts":
        worker_parts(args.qubits, args.attempts, args.length, args.out)
        return
    if args.worker:
        worker(args.worker, args.qubits, args.attempts, args.length, args.out)
        return
    path = args.plot_only or run(args)
    print_summary(json.loads(path.read_text(encoding="utf-8")))
    for written in plot(path):
        print(f"wrote {written}", flush=True)


if __name__ == "__main__":
    main()
