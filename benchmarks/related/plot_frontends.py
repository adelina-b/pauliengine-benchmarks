"""Figures of a ``python_frontends`` or ``native_backends`` result file.

* ``-table``   factor to PauliEngine per package and point, one panel per thread count
* ``-scaling`` runtime over the scans with one thread; only PauliEngine is in colour
* ``-string``  ranked time of one product of two single strings
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from ..utils import hardware
from ..utils.benchmark import route_stats

BLUE, LIGHT_BLUE, GRAY, INK, MUTED, SURFACE = "#2a78d6", "#86b6ee", "#b4b2aa", "#0b0b0b", "#52514e", "#fcfcfb"
MIDPOINT, RED = "#f0efec", "#e34948"
# Only PauliEngine is in colour; its other builds in a lighter blue, every other package grey.
EMPHASIS = {"pauliengine": BLUE, "pauliengine_gxx": LIGHT_BLUE, "pauliengine_msvc": LIGHT_BLUE}
# scan, n_terms, n_qubits, column heading
TABLE_POINTS = [
    ("terms_dense", 100, 64, "dense\n100"), ("terms_dense", 1000, 64, "dense\n1000"), ("terms_dense", 3162, 64, "dense\n3162"),
    ("terms_local", 100, 64, "weight 4\n100"), ("terms_local", 1000, 64, "weight 4\n1000"), ("terms_local", 3162, 64, "weight 4\n3162"),
    ("qubits_dense", 316, 256, "256 q\n316"), ("qubits_dense", 316, 1024, "1024 q\n316"),
]


def measurement_map(payload: dict) -> dict[tuple, dict]:
    return {(m["scan"], m["op"], m["n_terms"], m["n_qubits"]): m for m in payload["measurements"]}


def seconds(m: dict | None, lib: str, threads: int) -> float | None:
    if m is None or f"{lib}_t{threads}_times_s" not in m:
        return None
    return route_stats(m, f"{lib}_t{threads}")[0]


def ranked_libraries(payload: dict, measurements: dict[tuple, dict]) -> list[str]:
    """Packages with sums, fastest first by the mean log factor on the points all of them reach."""
    points = [k for k in measurements if k[0] != "string" and k[2] == 100 and k[3] == 64]

    def score(lib):
        logs = [math.log(seconds(measurements[k], lib, 1) / seconds(measurements[k], "pauliengine", 1))
                for k in points if seconds(measurements[k], lib, 1) and seconds(measurements[k], "pauliengine", 1)]
        return sum(logs) / len(logs) if logs else math.inf

    libs = [lib for lib in payload["libraries"] if math.isfinite(score(lib))]
    return sorted(libs, key=lambda lib: (lib != "pauliengine", score(lib)))


def format_factor(x: float) -> str:
    if x >= 9999.5:
        return f"{x / 1000:.0f}k"
    if x >= 99.5:
        return f"{x:.0f}"
    if x >= 9.95:
        return f"{x:.0f}"
    return f"{x:.2f}" if x < 0.995 else f"{x:.1f}"


def format_ms(seconds_value: float) -> str:
    ms = seconds_value * 1e3
    return f"{ms:.3g} ms" if ms < 1000 else f"{ms / 1000:.3g} s"


def plot_table(payload: dict, path: Path, footer: str) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    measurements = measurement_map(payload)
    cmap = LinearSegmentedColormap.from_list("factor", [BLUE, MIDPOINT, RED])
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=3.0)
    columns = [(op, *point) for op in ("product", "commutator") for point in TABLE_POINTS]
    thread_counts = payload["config"]["threads"]
    ranked = ranked_libraries(payload, measurements)
    panels = [(t, [lib for lib in ranked if t in payload["libraries"][lib]["threads"]]) for t in thread_counts]
    heights = [len(libs) + 2.2 for _, libs in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(15, 0.36 * sum(heights) + 1.2), squeeze=False,
                             gridspec_kw={"height_ratios": heights}, facecolor=SURFACE)
    for ax, (threads, libs) in zip(axes[:, 0], panels):
        ax.set_facecolor(SURFACE)
        for row, lib in enumerate(libs):
            for col, (op, scan, n_terms, n_qubits, _) in enumerate(columns):
                m = measurements.get((scan, op, n_terms, n_qubits))
                t, ref = seconds(m, lib, threads), seconds(m, "pauliengine", threads)
                if lib == "pauliengine" and t is not None:
                    color, text, ink = "white", format_ms(t), INK
                elif t is None or ref is None:
                    color, text, ink = "white", "–", MUTED
                else:
                    value = math.log10(t / ref)
                    color, text = cmap(norm(max(-1.0, min(3.0, value)))), format_factor(t / ref)
                    ink = "white" if value > 1.6 or value < -0.6 else INK
                ax.add_patch(plt.Rectangle((col + 0.03, row + 0.03), 0.94, 0.94, facecolor=color, edgecolor="none"))
                ax.text(col + 0.5, row + 0.5, text, ha="center", va="center", fontsize=8.5 if lib != "pauliengine" else 7.5,
                        color=ink)
        ax.set_xlim(0, len(columns))
        ax.set_ylim(len(libs), 0)
        ax.set_yticks([i + 0.5 for i in range(len(libs))])
        ax.set_yticklabels([payload["libraries"][lib]["name"] for lib in libs], fontsize=9.5, color=INK)
        ax.set_xticks([i + 0.5 for i in range(len(columns))])
        ax.set_xticklabels([c[4] for c in columns], fontsize=8, color=MUTED)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        half = len(TABLE_POINTS)
        ax.axvline(half, color=INK, lw=1.2)
        # a fixed distance above the column headings, whatever the number of rows
        for x, label in ((half / 2, "product"), (half * 1.5, "commutator")):
            ax.annotate(label, xy=(x, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 30),
                        textcoords="offset points", ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold")
        ax.set_title(f"{threads} thread{'s' if threads > 1 else ''}", loc="left", fontsize=11, color=INK, pad=30, fontweight="bold")
    fig.suptitle("Runtime factor relative to PauliEngine (first row: its absolute time). Below 1: faster than PauliEngine",
                 fontsize=13, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, "–: not measured (time limit, or above the package's qubit limit).  " + footer,
             fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.035, 1, 0.975))
    out = path.with_name(f"{path.stem}-table.png")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot_scaling(payload: dict, path: Path, footer: str) -> Path:
    import matplotlib.pyplot as plt

    measurements = measurement_map(payload)
    scans = payload["config"]["scans"]
    fig, axes = plt.subplots(2, len(scans), figsize=(5.4 * len(scans), 10.5), sharex="col", squeeze=False, facecolor=SURFACE)
    libs = ranked_libraries(payload, measurements)
    emphasis = EMPHASIS
    for row, op in enumerate(("product", "commutator")):
        for col, scan in enumerate(scans):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            labels = []
            for lib in reversed(libs):
                pts = sorted((m for k, m in measurements.items() if k[0] == scan["name"] and k[1] == op
                              and seconds(m, lib, 1) is not None), key=lambda m: m[scan["axis"]])
                if not pts:
                    continue
                xs = [m[scan["axis"]] for m in pts]
                ys = [seconds(m, lib, 1) for m in pts]
                color = emphasis.get(lib, GRAY)
                ax.plot(xs, ys, color=color, lw=2.2 if lib in emphasis else 1.2, marker="o", ms=4.5 if lib in emphasis else 3,
                        zorder=3 if lib in emphasis else 2)
                labels.append((xs[-1], ys[-1], payload["libraries"][lib]["name"], lib in emphasis))
            ax.set_xscale("log", base=2 if scan["axis"] == "n_qubits" else 10)
            ax.set_yscale("log")
            ax.grid(True, which="major", color="#e7e6e1", lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRAY)
            ax.tick_params(colors=MUTED, labelsize=8.5)
            right = max(scan["values"]) * (1.9 if scan["axis"] == "n_qubits" else 1.5) ** 3
            ax.set_xlim(min(scan["values"]) * 0.8, right)
            place_end_labels(ax, labels)
            if row == 0:
                ax.set_title(scan["title"], fontsize=11, color=INK)
            else:
                ax.set_xlabel("number of terms" if scan["axis"] == "n_terms" else "number of qubits", color=MUTED)
            if col == 0:
                ax.set_ylabel(f"{op} time [s], one thread", color=MUTED)
    fig.suptitle(payload.get("title", "Runtime of the Python frontends (lines end at the time limit)"), fontsize=13, color=INK)
    fig.text(0.5, 0.005, footer, ha="center", fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.025, 1, 0.975))
    out = path.with_name(f"{path.stem}-scaling.png")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def place_end_labels(ax, labels: list[tuple]) -> None:
    """Direct labels at the line ends, spread vertically so that they do not overlap."""
    low, high = ax.get_ylim()
    span = math.log10(high) - math.log10(low)
    min_gap = span * 0.04
    placed = []
    for x, y, name, strong in sorted(labels, key=lambda item: item[1]):
        target = math.log10(y)
        pos = max(target, placed[-1][0] + min_gap) if placed else target
        placed.append((pos, x, y, name, strong))
    for pos, x, y, name, strong in placed:
        ax.annotate(name, xy=(x, y), xytext=(x * 1.12, 10 ** pos), fontsize=8 if not strong else 8.5, va="center",
                    color=INK if strong else MUTED, fontweight="bold" if strong else "normal",
                    arrowprops={"arrowstyle": "-", "color": "#d9d8d2", "lw": 0.6, "shrinkA": 0, "shrinkB": 1})
    ax.set_ylim(low, max(high, 10 ** (placed[-1][0] + min_gap)) if placed else high)


def plot_strings(payload: dict, path: Path, footer: str) -> Path:
    import matplotlib.pyplot as plt

    measurements = measurement_map(payload)
    points = [q for q in (64, 1024) if any(k[0] == "string" and k[3] == q for k in measurements)]
    fig, axes = plt.subplots(1, len(points), figsize=(6.4 * len(points), 6.6), squeeze=False, facecolor=SURFACE)
    for ax, q in zip(axes[0], points):
        ax.set_facecolor(SURFACE)
        m = measurements[("string", "string", 1, q)]
        rows = sorted(((seconds(m, lib, 1), lib) for lib in payload["libraries"] if seconds(m, lib, 1)), reverse=True)
        for i, (t, lib) in enumerate(rows):
            native = payload["libraries"][lib].get("string_type") != "one-term sum"
            color = EMPHASIS.get(lib, GRAY)
            ax.hlines(i, 1, t * 1e9, color=color, lw=1.4, zorder=1)
            ax.plot(t * 1e9, i, "o", ms=8, mfc=color if native else SURFACE, mec=color, mew=1.8, zorder=2)
            ax.annotate(f"{t * 1e9:,.0f} ns", (t * 1e9, i), xytext=(9, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([payload["libraries"][lib]["name"] for _, lib in rows], fontsize=9.5, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(left=min(r[0] for r in rows) * 1e9 * 0.5, right=max(r[0] for r in rows) * 1e9 * 8)
        ax.grid(True, axis="x", which="major", color="#e7e6e1", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRAY)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", colors=MUTED, labelsize=8.5)
        ax.set_xlabel("time per product [ns]", color=MUTED)
        ax.set_title(f"{q} qubits", fontsize=11, color=INK)
    fig.suptitle("Product of two single dense Pauli strings, one thread. Filled: own string type; hollow: one-term sum",
                 fontsize=12.5, color=INK)
    fig.text(0.5, 0.005, footer, ha="center", fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    out = path.with_name(f"{path.stem}-string.png")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot(path: Path) -> list[Path]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    footer = f"{hardware.short_label(payload['hardware'])} | builds and versions: see the JSON"
    return [plot_table(payload, path, footer), plot_scaling(payload, path, footer), plot_strings(payload, path, footer)]
