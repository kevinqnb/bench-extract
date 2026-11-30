"""Figures and tables for the Smithsonian image <-> record join (LOTUS vs
Abacus/palimpzest), computed from the runs' own artifacts, so rerunning it
picks up new results:

    .venv/bin/python analysis/smithsonian.py [--out-dir DIR]

(Run with the environment's python, not `uv run`: a `uv run` that syncs
.venv without the abacus extra would remove palimpzest from under a running
Abacus join.)

Writes to experiments/results/analysis/smithsonian/ (gitignored): one vector
PDF per figure plus a PNG preview, and each table as .csv, .md and .tex.

Every number comes from a run's files: decisions from each method's
artifacts/pairs.csv; for a run whose join crashed after finishing its calls,
decisions replayed from its call log, only where RUNS marks that as exact
(LOTUS's replies are all "Answer: True/False", and its call-log answers
matched its own decisions 662/662 on the completed greedy thinking run).
Call statuses, timings and tokens come from the call log and metrics.json;
prefix-cache hit rates and MTP acceptance from each method's vLLM log. Runs
not finished yet are drawn as "pending", never dropped silently.

Subset rows restrict a run's decisions to the subset's 87 images x 55
records. The no-thinking runs were run on the full sample only, so their
subset rows have accuracy but no timing (their time covered the full sample).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "experiments" / "results" / "benchmark"
SAMPLES = REPO_ROOT / "data" / "smithsonian" / "samples"
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "results" / "analysis" / "smithsonian"
FULL_SAMPLE = "per-unit-5_max-jpgs-5_seed-0"
SUBSET_SAMPLE = "per-unit-5_max-jpgs-5_seed-0_subset-per-unit-2_seed-0"

# --- Style: ACM acmart body face (Linux Libertine); DAB's arXiv PDF is set
# in a Times clone (Nimbus Roman) -- set FONT_FAMILY to "Liberation Serif"
# to match a Times venue instead.
FONT_FAMILY = "Linux Libertine O"
FONT_SIZE = 8  # pt, ACM figure text
SINGLE_COLUMN_IN = 3.33  # acmart column width
DOUBLE_COLUMN_IN = 7.0
# dataviz reference palette slots 1-2, validated on white (all-pairs CVD
# dE 24.7, normal-vision 33.6). Blue is always LOTUS, orange always Abacus.
SYSTEM_COLOR = {"lotus": "#2a78d6", "abacus": "#eb6834"}
SYSTEM_LABEL = {"lotus": "LOTUS", "abacus": "Abacus (palimpzest)"}
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SURFACE = "#ffffff"
CONDITIONS = [  # (thinking, decoding) in display order
    ("off", "greedy"), ("off", "sampled"), ("on", "greedy"), ("on", "sampled"),
]
CONDITION_LABEL = {
    ("off", "greedy"): "No thinking\ngreedy", ("off", "sampled"): "No thinking\nsampled",
    ("on", "greedy"): "Thinking\ngreedy", ("on", "sampled"): "Thinking\nsampled",
}
# precision-recall points: shape = thinking (circle off, triangle on),
# fill = decoding (filled greedy, hollow sampled)
THINKING_MARKER = {"off": "o", "on": "^"}


@dataclass(frozen=True)
class RunSpec:
    """One (config, method) result and how to read it"""
    config_id: str
    method: str
    thinking: str  # "on" / "off"
    decoding: str  # "greedy" / "sampled"
    sample: str  # the sample the run itself used
    replay_from_calls: bool = False  # decisions replayed from the call log (exact, see docstring)


RUNS = [
    RunSpec("2026-11-23-smithsonian-static-nothink-01", "lotus", "off", "greedy", FULL_SAMPLE),
    RunSpec("2026-11-23-smithsonian-static-nothink-01", "abacus", "off", "greedy", FULL_SAMPLE),
    RunSpec("2026-11-23-smithsonian-static-nothink-sampled-01", "lotus", "off", "sampled", FULL_SAMPLE),
    RunSpec("2026-11-23-smithsonian-static-nothink-sampled-01", "abacus", "off", "sampled", FULL_SAMPLE),
    RunSpec("2026-11-28-smithsonian-static-think-mtp-sampled-01", "lotus", "on", "sampled", FULL_SAMPLE),
    RunSpec("2026-11-28-smithsonian-static-think-mtp-sampled-01", "abacus", "on", "sampled", FULL_SAMPLE),
    RunSpec("2026-11-25-smithsonian-subset-think-mtp-01", "lotus", "on", "greedy", SUBSET_SAMPLE),
    RunSpec("2026-11-25-smithsonian-subset-think-mtp-01", "abacus", "on", "greedy", SUBSET_SAMPLE),
    RunSpec("2026-11-25-smithsonian-subset-think-mtp-sampled-01", "lotus", "on", "sampled", SUBSET_SAMPLE,
            replay_from_calls=True),
    RunSpec("2026-11-27-smithsonian-subset-think-mtp-sampled-abacus-01", "abacus", "on", "sampled", SUBSET_SAMPLE),
]

VLLM_METRICS = re.compile(
    r"Running: (\d+) reqs, Waiting: (\d+) reqs.*?Prefix cache hit rate: ([\d.]+)%")
MTP_ACCEPTANCE = re.compile(r"Mean acceptance length: ([\d.]+)")


@dataclass
class Row:
    spec: RunSpec
    scope: str  # "full" / "subset": the pairs the scores cover
    pending: bool = False
    precision: float = float("nan")
    recall: float = float("nan")
    f1: float = float("nan")
    n_predicted: int = 0
    n_pairs: int = 0
    n_gold: int = 0
    timed: bool = False  # the run itself covered exactly these pairs
    setup_h: float = float("nan")
    calls_h: float = float("nan")
    total_h: float = float("nan")
    calls_per_s: float = float("nan")
    prompt_mtok: float = float("nan")
    completion_mtok: float = float("nan")
    statuses: dict = field(default_factory=dict)
    no_answer: int = 0
    max_call_min: float = float("nan")
    prefix_hit_pct: float = float("nan")
    mtp_acceptance: float = float("nan")


def sample_pairs(sample: str) -> tuple[set, set, set]:
    """(images, records, gold pairs) of a sample"""
    with open(SAMPLES / sample / "gold_pairs.csv", newline="") as gold_file:
        gold = {(r["jpg_path"], r["record_id"]) for r in csv.DictReader(gold_file)}
    return {i for i, _ in gold}, {r for _, r in gold}, gold


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def call_log(method_dir: Path) -> list[dict]:
    artifacts = method_dir / "artifacts"
    for name in ("calls.csv", "calls.live.csv"):
        if (artifacts / name).exists():
            return read_csv(artifacts / name)
    return []


def status_of(call: dict) -> str:
    """A call's status; logs from before `empty` existed recorded a reply with
    no text that stopped normally as `ok` with an empty reply"""
    reply = call.get("reply", call.get("reply_tail"))
    if call["status"] == "ok" and reply == "" and call.get("finish_reason") == "stop":
        return "empty"
    return call["status"]


def vllm_stats(method_dir: Path) -> tuple[float, float]:
    """(mean logged prefix-cache hit %, mean MTP acceptance length) while busy"""
    logs = sorted(method_dir.glob("vllm-*.log"))
    if not logs:
        return float("nan"), float("nan")
    text = logs[0].read_text(errors="replace")
    hits = [float(h) for running, waiting, h in VLLM_METRICS.findall(text)
            if int(running) or int(waiting)]
    accepted = [float(a) for a in MTP_ACCEPTANCE.findall(text)]
    return (statistics.mean(hits) if hits else float("nan"),
            statistics.mean(accepted) if accepted else float("nan"))


def build_row(spec: RunSpec, scope: str) -> Row:
    images, records, gold = sample_pairs(FULL_SAMPLE if scope == "full" else SUBSET_SAMPLE)
    row = Row(spec, scope, n_pairs=len(images) * len(records), n_gold=len(gold))
    method_dir = RESULTS / spec.config_id / spec.method
    finished = (method_dir / "metrics.json").exists()
    calls = call_log(method_dir)
    if not finished and not (spec.replay_from_calls and calls):
        row.pending = True
        return row
    in_scope = lambda pair: pair[0] in images and pair[1] in records  # noqa: E731
    if finished:
        decided = {(r["image_id"], r["record_id"]) for r in read_csv(method_dir / "artifacts" / "pairs.csv")}
    else:
        decided = {(c["image_id"], c["record_id"]) for c in calls
                   if status_of(c) == "ok" and c.get("answer") == "true"}
    predicted = {p for p in decided if in_scope(p)}
    hits = len(predicted & gold)
    row.n_predicted = len(predicted)
    row.precision = hits / len(predicted) if predicted else 0.0
    row.recall = hits / len(gold)
    row.f1 = 2 * row.precision * row.recall / (row.precision + row.recall) if hits else 0.0

    scoped_calls = [c for c in calls if in_scope((c["image_id"], c["record_id"]))]
    for c in scoped_calls:
        status = status_of(c)
        row.statuses[status] = row.statuses.get(status, 0) + 1
    row.no_answer = sum(n for s, n in row.statuses.items() if s != "ok")
    row.timed = spec.sample == (FULL_SAMPLE if scope == "full" else SUBSET_SAMPLE)
    if not row.timed or not calls:
        return row
    starts = [float(c["started_seconds"]) for c in calls]
    ends = [float(c["started_seconds"]) + float(c["seconds"]) for c in calls]
    row.setup_h = min(starts) / 3600
    row.calls_h = (max(ends) - min(starts)) / 3600
    row.calls_per_s = len(calls) / (max(ends) - min(starts))
    row.max_call_min = max(float(c["seconds"]) for c in calls) / 60
    if finished:
        metrics = json.loads((method_dir / "metrics.json").read_text())
        m = spec.method
        row.total_h = metrics[f"{m}_elapsed_seconds"] / 3600
        row.prompt_mtok = metrics[f"{m}_prompt_tokens"] / 1e6
        row.completion_mtok = metrics[f"{m}_completion_tokens"] / 1e6
    else:  # replayed: the join never reported its total; calls bound it
        row.total_h = max(ends) / 3600
        row.prompt_mtok = sum(int(c["prompt_tokens"] or 0) for c in calls) / 1e6
        row.completion_mtok = sum(int(c["completion_tokens"] or 0) for c in calls) / 1e6
    row.prefix_hit_pct, row.mtp_acceptance = vllm_stats(method_dir)
    return row


def all_rows() -> list[Row]:
    rows = []
    for spec in RUNS:
        if spec.sample == FULL_SAMPLE:
            rows.append(build_row(spec, "full"))
        rows.append(build_row(spec, "subset"))
    return rows


def pick(rows: list[Row], scope: str, method: str, condition: tuple) -> Row | None:
    """The row for one (scope, system, condition): a run made on exactly
    these pairs first, then a larger run restricted to them; finished before
    pending"""
    matches = [r for r in rows if r.scope == scope and r.spec.method == method
               and (r.spec.thinking, r.spec.decoding) == condition]
    matches.sort(key=lambda r: (r.pending, not r.timed))
    return matches[0] if matches else None


def own_run(rows: list[Row], scope: str, method: str, condition: tuple) -> Row | None:
    """The run made on exactly this scope's pairs (finished or pending): the
    only kind whose time, cache and call figures describe this scope"""
    own_sample = FULL_SAMPLE if scope == "full" else SUBSET_SAMPLE
    matches = [r for r in rows if r.scope == scope and r.spec.sample == own_sample
               and r.spec.method == method and (r.spec.thinking, r.spec.decoding) == condition]
    return matches[0] if matches else None


# ---------------------------------------------------------------- figures
def style() -> None:
    families = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [FONT_FAMILY, "Liberation Serif", "DejaVu Serif"] if FONT_FAMILY in families
        else ["Liberation Serif", "DejaVu Serif"],
        "font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE + 1, "axes.titleweight": "bold",
        "axes.labelsize": FONT_SIZE, "xtick.labelsize": FONT_SIZE - 1, "ytick.labelsize": FONT_SIZE - 1,
        "legend.fontsize": FONT_SIZE - 1, "legend.frameon": False,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK_2,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "hatch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def save(fig, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=200)
    plt.close(fig)


def header(fig, title: str, extra_handles=()) -> None:
    """Figure title, then one legend row (systems first), then the panels"""
    fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=FONT_SIZE + 1.5, fontweight="bold")
    systems = [Patch(facecolor=SYSTEM_COLOR[m], label=SYSTEM_LABEL[m]) for m in ("lotus", "abacus")]
    fig.legend(handles=[*systems, *extra_handles], loc="upper left", bbox_to_anchor=(0.01, 0.905),
               ncol=len(systems) + len(extra_handles), handlelength=1.2, columnspacing=1.2, borderaxespad=0)


def system_legend(ax, extra=()) -> None:
    handles = [Patch(facecolor=SYSTEM_COLOR[m], label=SYSTEM_LABEL[m]) for m in ("lotus", "abacus")]
    ax.legend(handles=[*handles, *extra], loc="upper left", ncol=len(handles) + len(extra),
              bbox_to_anchor=(0, 1.02), borderaxespad=0, handlelength=1.2, columnspacing=1.0)


def grouped_bars(ax, rows: list[Row], value, conditions, ylabel, ylim=None, fmt="{:.2f}", label_values=False):
    """One group per condition, one bar per system; a pending run is a
    labelled empty slot, never a zero bar"""
    width, gap = 0.36, 0.04
    for c_index, condition in enumerate(conditions):
        for s_index, method in enumerate(("lotus", "abacus")):
            x = c_index + (s_index - 0.5) * (width + gap)
            r = pick(rows, rows[0].scope, method, condition)
            if r is None or r.pending or value(r) != value(r):
                ax.text(x, 0, "pending" if r is not None and r.pending else "n/a", rotation=90,
                        ha="center", va="bottom", fontsize=FONT_SIZE - 2, color=MUTED)
                continue
            v = value(r)
            ax.bar(x, v, width, color=SYSTEM_COLOR[method], linewidth=0)
            if label_values:
                ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=FONT_SIZE - 2, color=INK_2)
    ax.set_xticks(range(len(conditions)), [c[1].capitalize() for c in conditions])
    for thinking, name in (("off", "No thinking"), ("on", "Thinking")):
        xs = [i for i, c in enumerate(conditions) if c[0] == thinking]
        if xs:
            ax.annotate(name, xy=(sum(xs) / len(xs), 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -20), textcoords="offset points", ha="center", va="top",
                        fontsize=FONT_SIZE - 1, color=INK)
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.6, len(conditions) - 0.4)
    ax.set_ylim(0, ylim) if ylim else ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", length=0)


def figure_quality(rows: list[Row], scope: str, out_dir: Path) -> None:
    scoped = [r for r in rows if r.scope == scope]
    conditions = [c for c in CONDITIONS if any((r.spec.thinking, r.spec.decoding) == c for r in scoped)]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN_IN, 2.4), sharey=True)
    for ax, (name, value) in zip(axes, [("Precision", lambda r: r.precision),
                                        ("Recall", lambda r: r.recall), ("F1", lambda r: r.f1)]):
        grouped_bars(ax, scoped, value, conditions, "Score" if ax is axes[0] else "", ylim=1.0,
                     label_values=(name == "F1"))
        ax.set_title(name, loc="left")
    n_pairs, n_gold = scoped[0].n_pairs, scoped[0].n_gold
    what = "full sample" if scope == "full" else "subset"
    header(fig, f"Join quality, {what} ({n_pairs:,} pairs, {n_gold} correct)")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    save(fig, out_dir, f"quality_{scope}")


def figure_precision_recall(rows: list[Row], scope: str, out_dir: Path) -> None:
    scoped = [r for c in CONDITIONS for m in ("lotus", "abacus")
              if (r := pick(rows, scope, m, c)) is not None and not r.pending]
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_IN, 2.6))
    for r in sorted(scoped, key=lambda r: r.spec.decoding):  # hollow (sampled) on top
        color = SYSTEM_COLOR[r.spec.method]
        hollow = r.spec.decoding == "sampled"
        ax.scatter(r.recall, r.precision, s=46 if hollow else 34, marker=THINKING_MARKER[r.spec.thinking],
                   facecolor="none" if hollow else color, edgecolor=color, linewidth=1.3, zorder=3)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True, axis="both")
    what = "full sample" if scope == "full" else "subset"
    ax.set_title(f"Precision vs. recall, {what}", loc="left")
    systems = [Line2D([], [], color=SYSTEM_COLOR[m], linewidth=3, label=SYSTEM_LABEL[m]) for m in ("lotus", "abacus")]
    shapes = [Line2D([], [], marker="o", linestyle="", color=INK_2, markersize=5, label="No thinking"),
              Line2D([], [], marker="^", linestyle="", color=INK_2, markersize=5, label="Thinking"),
              Line2D([], [], marker="s", linestyle="", markerfacecolor=INK_2, markeredgecolor=INK_2,
                     markersize=5, label="Greedy (filled)"),
              Line2D([], [], marker="s", linestyle="", markerfacecolor=SURFACE, markeredgecolor=INK_2,
                     markersize=5, label="Sampled (hollow)")]
    ax.legend(handles=systems + shapes, loc="upper right", ncol=1, handlelength=1.2, borderaxespad=0.2)
    save(fig, out_dir, f"precision_recall_{scope}")


def figure_time(rows: list[Row], out_dir: Path) -> None:
    panels = [("full", "Full sample"), ("subset", "Subset")]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_IN, 2.4))
    for ax, (scope, title) in zip(axes, panels):
        labels, y = [], 0
        for condition in CONDITIONS:
            for method in ("lotus", "abacus"):
                r = own_run(rows, scope, method, condition)
                if r is None:
                    continue
                labels.append(f"{SYSTEM_LABEL[method].split(' ')[0]}, {CONDITION_LABEL[condition].replace(chr(10), ' ').lower()}")
                if r.pending:
                    ax.text(0.15, y, "pending", va="center", fontsize=FONT_SIZE - 2, color=MUTED)
                else:
                    color = SYSTEM_COLOR[method]
                    ax.barh(y, r.setup_h, 0.62, color=SURFACE, edgecolor=color, hatch="////", linewidth=0.6)
                    ax.barh(y, r.total_h - r.setup_h, 0.62, left=r.setup_h, color=color, linewidth=0)
                    ax.text(r.total_h, y, f" {r.total_h:.1f} h", va="center", fontsize=FONT_SIZE - 2, color=INK_2)
                y += 1
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.15)
        ax.set_xlabel("Join wall-clock time (hours)")
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.set_title(title, loc="left")
        ax.tick_params(axis="y", length=0)
    setup = Patch(facecolor=SURFACE, edgecolor=INK_2, hatch="////", linewidth=0.6, label="setup before first call")
    header(fig, "Join time", [setup])
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    save(fig, out_dir, "time")


def figure_loops(rows: list[Row], out_dir: Path) -> None:
    conditions = [("subset", ("on", "greedy")), ("subset", ("on", "sampled")), ("full", ("on", "sampled"))]
    labels = {("subset", ("on", "greedy")): "Subset\ngreedy", ("subset", ("on", "sampled")): "Subset\nsampled",
              ("full", ("on", "sampled")): "Full sample\nsampled"}
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_IN, 1.9))
    width, gap = 0.36, 0.04
    for c_index, (scope, condition) in enumerate(conditions):
        for s_index, method in enumerate(("lotus", "abacus")):
            x = c_index + (s_index - 0.5) * (width + gap)
            r = own_run(rows, scope, method, condition)
            if r is None or r.pending:
                ax.text(x, 0, "pending", rotation=90, ha="center", va="bottom", fontsize=FONT_SIZE - 2, color=MUTED)
                continue
            share = 100 * r.statuses.get("truncated", 0) / max(1, sum(r.statuses.values()))
            ax.bar(x, share, width, color=SYSTEM_COLOR[method], linewidth=0)
            ax.text(x, share, f"{share:.1f}%", ha="center", va="bottom", fontsize=FONT_SIZE - 2, color=INK_2)
    ax.set_xticks(range(len(conditions)), [labels[c] for c in conditions])
    ax.set_ylim(0, 5)
    ax.set_ylabel("Calls (%)")
    ax.tick_params(axis="x", length=0)
    ax.set_title("Thinking calls that hit the token cap", loc="left")
    system_legend(ax)
    ax.legend_.set_bbox_to_anchor((0, 0.98))
    save(fig, out_dir, "loops")


def figure_cache(rows: list[Row], out_dir: Path) -> None:
    order = [("full", ("off", "greedy")), ("full", ("off", "sampled")), ("full", ("on", "sampled")),
             ("subset", ("on", "greedy")), ("subset", ("on", "sampled"))]
    labels = ["Full\nno thinking\ngreedy", "Full\nno thinking\nsampled", "Full\nthinking\nsampled",
              "Subset\nthinking\ngreedy", "Subset\nthinking\nsampled"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_IN, 2.6))
    width, gap = 0.36, 0.04
    for ax, (title, value, ylabel) in zip(axes, [
        ("Prefix-cache hit rate", lambda r: r.prefix_hit_pct, "Mean logged hit rate (%)"),
        ("Throughput", lambda r: r.calls_per_s, "Calls per second")]):
        for c_index, (scope, condition) in enumerate(order):
            for s_index, method in enumerate(("lotus", "abacus")):
                x = c_index + (s_index - 0.5) * (width + gap)
                r = own_run(rows, scope, method, condition)
                if r is None or r.pending or value(r) != value(r):
                    ax.text(x, 0, "pending", rotation=90, ha="center", va="bottom", fontsize=FONT_SIZE - 2, color=MUTED)
                    continue
                ax.bar(x, value(r), width, color=SYSTEM_COLOR[method], linewidth=0)
        ax.set_xticks(range(len(order)), labels)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 100) if "hit" in title else ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left")
    header(fig, "Prompt reuse and throughput")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    save(fig, out_dir, "cache_throughput")


# ----------------------------------------------------------------- tables
def fmt(value, spec: str) -> str:
    return "–" if value != value else format(value, spec)


def results_table(rows: list[Row], scope: str) -> list[dict]:
    out = []
    for condition in CONDITIONS:
        for method in ("lotus", "abacus"):
            r = pick(rows, scope, method, condition)
            if r is None:
                continue
            base = {"System": SYSTEM_LABEL[method], "Thinking": condition[0], "Decoding": condition[1]}
            if r.pending:
                out.append({**base, "Precision": "pending"})
                continue
            out.append({**base,
                        "Precision": fmt(r.precision, ".3f"), "Recall": fmt(r.recall, ".3f"), "F1": fmt(r.f1, ".3f"),
                        "Predicted": f"{r.n_predicted:,}", "No answer": f"{r.no_answer:,}",
                        "Time (h)": fmt(r.total_h, ".1f") if r.timed else "–",
                        "Setup (min)": fmt(r.setup_h * 60, ".1f") if r.timed else "–",
                        "Calls/s": fmt(r.calls_per_s, ".2f") if r.timed else "–",
                        "Prompt tok (M)": fmt(r.prompt_mtok, ".1f") if r.timed else "–",
                        "Output tok (M)": fmt(r.completion_mtok, ".2f") if r.timed else "–"})
    return out


def reliability_table(rows: list[Row]) -> list[dict]:
    out = []
    for r in rows:
        if not r.timed or r.pending:
            continue
        s = r.statuses
        out.append({"Sample": "full" if r.scope == "full" else "subset", "System": SYSTEM_LABEL[r.spec.method],
                    "Thinking": r.spec.thinking, "Decoding": r.spec.decoding,
                    "Calls": f"{sum(s.values()):,}", "Truncated": s.get("truncated", 0),
                    "Timeouts": s.get("timeout", 0), "Errors": s.get("error", 0), "Empty": s.get("empty", 0),
                    "Slowest call (min)": fmt(r.max_call_min, ".1f"),
                    "MTP accept. len.": fmt(r.mtp_acceptance, ".2f")})
    return out


def write_table(table: list[dict], out_dir: Path, name: str, caption: str) -> None:
    if not table:
        return
    columns = list(dict.fromkeys(k for row in table for k in row))
    with open(out_dir / f"{name}.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(table)
    md = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    md += ["| " + " | ".join(str(row.get(c, "")) for c in columns) + " |" for row in table]
    (out_dir / f"{name}.md").write_text(f"**{caption}**\n\n" + "\n".join(md) + "\n")
    tex = ["\\begin{table}[t]", f"\\caption{{{caption}}}", "\\small", "\\begin{tabular}{" + "l" * 3 + "r" * (len(columns) - 3) + "}",
           "\\toprule", " & ".join(columns) + " \\\\", "\\midrule"]
    tex += [" & ".join(str(row.get(c, "")).replace("%", "\\%").replace("–", "--") for c in columns) + " \\\\" for row in table]
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (out_dir / f"{name}.tex").write_text("\n".join(tex) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    style()
    rows = all_rows()
    figure_quality(rows, "subset", args.out_dir)
    figure_quality(rows, "full", args.out_dir)
    figure_precision_recall(rows, "subset", args.out_dir)
    figure_precision_recall(rows, "full", args.out_dir)
    figure_time(rows, args.out_dir)
    figure_loops(rows, args.out_dir)
    figure_cache(rows, args.out_dir)
    write_table(results_table(rows, "subset"), args.out_dir, "results_subset",
                "Join results on the subset (4,785 pairs, 87 correct). No-thinking rows are full-sample runs restricted to these pairs, so they carry no timing.")
    write_table(results_table(rows, "full"), args.out_dir, "results_full",
                "Join results on the full sample (30,872 pairs, 227 correct).")
    write_table(reliability_table(rows), args.out_dir, "reliability",
                "Calls without an answer, by cause, per run.")
    for path in sorted(args.out_dir.glob("*")):
        print(path)


if __name__ == "__main__":
    main()
