import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib import ticker

# Project root on path so figure derivations can import live test case lists
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

out_dir = os.path.join(project_root, "docs", "assets")
os.makedirs(out_dir, exist_ok=True)

THEMES = {
    "light": {
        "suffix": "",
        "bg": "#ffffff",
        "panel": "#f8fafc",
        "text": "#0f172a",
        "muted": "#475569",
        "grid": "#e2e8f0",
        "grid_minor": "#f1f5f9",
        "spine": "#cbd5e1",
        "edge": "#ffffff",
        "badge_bg": "#f1f5f9",
        "badge_edge": "#cbd5e1",
        "h1": "#0284c7",
        "h3": "#38bdf8",
        "h5": "#7c3aed",
        "mrr": "#0d9488",
        "dense": "#94a3b8",
        "fts5": "#0284c7",
        "cosine": "#d97706",
        "cross": "#7c3aed",
        "oracle": "#2563eb",
        "cmap": "Blues",
    },
    "dark": {
        "suffix": "_dark",
        "bg": "#0d1117",
        "panel": "#161b22",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "grid": "#21262d",
        "grid_minor": "#161b22",
        "spine": "#30363d",
        "edge": "#0d1117",
        "badge_bg": "#161b22",
        "badge_edge": "#30363d",
        "h1": "#38bdf8",
        "h3": "#7dd3fc",
        "h5": "#a78bfa",
        "mrr": "#2dd4bf",
        "dense": "#6e7681",
        "fts5": "#38bdf8",
        "cosine": "#f59e0b",
        "cross": "#a78bfa",
        "oracle": "#60a5fa",
        "cmap": "GnBu",
    },
}


def _load_benchmark() -> dict:
    results_path = os.path.join(project_root, "data", "benchmark_results.json")
    if os.path.exists(results_path):
        with open(results_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _style_axes(ax, theme: dict, grid_axis: str = "y"):
    ax.set_facecolor(theme["bg"])
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.7, alpha=0.85, color=theme["grid"])
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(theme["spine"])
    ax.spines["bottom"].set_color(theme["spine"])
    ax.tick_params(colors=theme["muted"], labelsize=9.0)


def _save(fig, basename: str, theme: dict):
    path = os.path.join(out_dir, f"{basename}{theme['suffix']}.png")
    fig.savefig(path, dpi=220, facecolor=theme["bg"], bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)
    return path


def generate_figure_1_retrieval_benchmark(theme_name: str, theme: dict):
    """Figure 1: Multi-Strategy Retrieval Benchmark Across 60 Ground-Truth Queries."""
    strategies = [
        "SQLite Exact\n(Oracle Upper Bound)",
        "ChromaDB Base\n(Dense Vector)",
        "SQLite FTS5\n(Lexical BM25)",
        "Reranked Cosine\n(Dense Fallback)",
        "Reranked Hybrid\n(Cross-Encoder)",
    ]
    bench_data = _load_benchmark().get("overall", {})
    strat_keys = [
        "SQLite Exact Query",
        "ChromaDB Base Vector",
        "FTS5 Lexical Search (BM25)",
        "Reranked Search (Cosine)",
        "Reranked Hybrid (Cross-Encoder)",
    ]
    if bench_data:
        h1 = [bench_data.get(k, {}).get("hit@1", 0.0) for k in strat_keys]
        h3 = [bench_data.get(k, {}).get("hit@3", 0.0) for k in strat_keys]
        h5 = [bench_data.get(k, {}).get("hit@5", 0.0) for k in strat_keys]
        mrr = [bench_data.get(k, {}).get("mrr", 0.0) for k in strat_keys]
    else:
        h1 = [1.000, 0.317, 0.467, 0.317, 0.717]
        h3 = [1.000, 0.567, 0.583, 0.567, 0.833]
        h5 = [1.000, 0.683, 0.667, 0.700, 0.883]
        mrr = [1.000, 0.445, 0.535, 0.449, 0.781]

    x = np.arange(len(strategies))
    width = 0.185

    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(11.6, 5.8))
    fig.patch.set_facecolor(theme["bg"])
    _style_axes(ax, theme, "y")

    series = [
        (-1.5, h1, "Hit@1", theme["h1"]),
        (-0.5, h3, "Hit@3", theme["h3"]),
        (0.5, h5, "Hit@5", theme["h5"]),
        (1.5, mrr, "MRR", theme["mrr"]),
    ]
    for offset, vals, label, color in series:
        rects = ax.bar(
            x + offset * width,
            vals,
            width,
            label=label,
            color=color,
            edgecolor=theme["edge"],
            linewidth=0.6,
            zorder=3,
        )
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="600",
                color=theme["text"],
            )

    ax.set_ylabel("Score (0.00 - 1.00)", fontsize=10, fontweight="600", color=theme["text"], labelpad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(strategies, fontsize=8.8, fontweight="600", color=theme["text"])
    ax.set_ylim(0, 1.24)
    ax.set_xlim(-0.58, len(strategies) - 0.42)

    ax.axvline(0.5, color=theme["spine"], linestyle="--", linewidth=1.2, zorder=2)
    badge = {
        "boxstyle": "round,pad=0.32",
        "facecolor": theme["badge_bg"],
        "edgecolor": theme["badge_edge"],
        "linewidth": 0.8,
    }
    ax.text(0.0, 1.14, "Oracle Baseline", ha="center", va="center", fontsize=8.0, fontweight="700", color=theme["muted"], bbox=badge)
    ax.text(2.5, 1.14, "Evaluated Retrieval & Neural Re-Ranking Pipelines", ha="center", va="center", fontsize=8.0, fontweight="700", color=theme["muted"], bbox=badge)

    legend = ax.legend(
        frameon=True,
        facecolor=theme["panel"],
        edgecolor=theme["spine"],
        fontsize=8.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=4,
    )
    for txt in legend.get_texts():
        txt.set_color(theme["text"])

    fig.suptitle(
        "Multi-Strategy Retrieval Benchmark (60 Ground-Truth Queries)",
        fontsize=12.5,
        fontweight="700",
        color=theme["text"],
        y=0.98,
    )
    ax.set_title(
        "SQLite Exact runs ground-truth SQL as an oracle upper bound  ·  Cross-Encoder lifts Hit@1 from 0.32 → 0.72 (+126%)",
        fontsize=8.6,
        color=theme["muted"],
        pad=10,
    )

    path = _save(fig, "retrieval_benchmark", theme)
    print(f"[1/4] {theme_name}: {path}")


def generate_figure_2_latency_tradeoff(theme_name: str, theme: dict):
    """Figure 2: Retrieval Latency vs. Accuracy Pareto Trade-Off."""
    bench_data = _load_benchmark().get("overall", {})

    def _get(key, metric, fallback):
        return (bench_data.get(key, {}) or {}).get(metric, fallback)

    data = [
        {
            "name": "SQLite Exact (Oracle)",
            "latency": _get("SQLite Exact Query", "latency_ms", 1.42),
            "mrr": _get("SQLite Exact Query", "mrr", 1.000),
            "h1": _get("SQLite Exact Query", "hit@1", 1.000),
            "color": theme["oracle"],
            "marker": "s",
            "offset": (16, -2),
            "ha": "left",
        },
        {
            "name": "SQLite FTS5 (BM25)",
            "latency": _get("FTS5 Lexical Search (BM25)", "latency_ms", 5.52),
            "mrr": _get("FTS5 Lexical Search (BM25)", "mrr", 0.535),
            "h1": _get("FTS5 Lexical Search (BM25)", "hit@1", 0.467),
            "color": theme["fts5"],
            "marker": "o",
            "offset": (16, 4),
            "ha": "left",
        },
        {
            "name": "ChromaDB Base Vector",
            "latency": _get("ChromaDB Base Vector", "latency_ms", 18.51),
            "mrr": _get("ChromaDB Base Vector", "mrr", 0.445),
            "h1": _get("ChromaDB Base Vector", "hit@1", 0.317),
            "color": theme["dense"],
            "marker": "^",
            "offset": (-14, -28),
            "ha": "right",
        },
        {
            "name": "Reranked (Cosine Fallback)",
            "latency": _get("Reranked Search (Cosine)", "latency_ms", 26.40),
            "mrr": _get("Reranked Search (Cosine)", "mrr", 0.449),
            "h1": _get("Reranked Search (Cosine)", "hit@1", 0.317),
            "color": theme["cosine"],
            "marker": "D",
            "offset": (18, -22),
            "ha": "left",
        },
        {
            "name": "Reranked Hybrid (Cross-Encoder)",
            "latency": _get("Reranked Hybrid (Cross-Encoder)", "latency_ms", 510.33),
            "mrr": _get("Reranked Hybrid (Cross-Encoder)", "mrr", 0.781),
            "h1": _get("Reranked Hybrid (Cross-Encoder)", "hit@1", 0.717),
            "color": theme["cross"],
            "marker": "*",
            "offset": (-16, 12),
            "ha": "right",
        },
    ]

    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    fig.patch.set_facecolor(theme["bg"])
    _style_axes(ax, theme, "both")
    ax.grid(True, which="minor", linestyle=":", linewidth=0.5, alpha=0.5, color=theme["grid_minor"])

    stat_sorted = sorted([d for d in data if "Oracle" not in d["name"]], key=lambda d: d["latency"])
    pareto_pts = []
    best_mrr = -1.0
    for pt in stat_sorted:
        if pt["mrr"] > best_mrr:
            pareto_pts.append(pt)
            best_mrr = pt["mrr"]
    if len(pareto_pts) >= 2:
        ax.plot(
            [p["latency"] for p in pareto_pts],
            [p["mrr"] for p in pareto_pts],
            linestyle="--",
            color=theme["cross"],
            linewidth=1.8,
            alpha=0.8,
            zorder=3,
            label="Statistical Retrieval Pareto Frontier",
        )

    for item in data:
        size = 280 if item["marker"] == "*" else 145
        ax.scatter(
            item["latency"],
            item["mrr"],
            s=size,
            color=item["color"],
            marker=item["marker"],
            edgecolor=theme["edge"],
            linewidth=1.0,
            zorder=5,
        )
        label_text = f"{item['name']}\n{item['latency']:.2f} ms  ·  MRR {item['mrr']:.3f}  ·  Hit@1 {item['h1']:.3f}"
        ax.annotate(
            label_text,
            xy=(item["latency"], item["mrr"]),
            xytext=item["offset"],
            textcoords="offset points",
            fontsize=7.9,
            fontweight="600",
            color=theme["text"],
            ha=item["ha"],
            multialignment="left",
            bbox={
                "boxstyle": "round,pad=0.34",
                "facecolor": theme["panel"],
                "edgecolor": item["color"],
                "alpha": 0.96,
                "linewidth": 1.0,
            },
            arrowprops={"arrowstyle": "->", "color": item["color"], "lw": 0.95, "alpha": 0.85},
        )

    ax.set_xscale("log")
    ax.set_xlim(0.5, 1600)
    ax.set_ylim(0.24, 1.12)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:g} ms"))

    ax.set_xlabel("Per-Query Mean Latency (log scale, warm CPU singletons)", fontsize=10, fontweight="600", color=theme["text"], labelpad=8)
    ax.set_ylabel("Mean Reciprocal Rank (MRR)", fontsize=10, fontweight="600", color=theme["text"], labelpad=8)

    legend = ax.legend(frameon=True, facecolor=theme["panel"], edgecolor=theme["spine"], fontsize=8.5, loc="lower right")
    for txt in legend.get_texts():
        txt.set_color(theme["text"])

    fig.suptitle(
        "Retrieval Latency vs. Accuracy Trade-Off (60 Queries)",
        fontsize=12.5,
        fontweight="700",
        color=theme["text"],
        y=0.98,
    )
    ax.set_title(
        "Cosine fallback executes in 26.4 ms after embedding reuse  ·  Cross-Encoder adds precision for qualitative queries",
        fontsize=8.6,
        color=theme["muted"],
        pad=10,
    )

    path = _save(fig, "retrieval_latency_tradeoff", theme)
    print(f"[2/4] {theme_name}: {path}")


def generate_figure_3_stratified_categories(theme_name: str, theme: dict):
    """Figure 3: Category-Stratified Retrieval Performance."""
    categories = [
        "Structured Queries (n=20)\nState, Equipment & Safety",
        "Qualitative Queries (n=20)\nFreight Jargon & Notes",
        "Multi-Constraint Hybrid (n=20)\nFilter + Qualitative Need",
    ]
    cat_data = _load_benchmark().get("categories", {})
    cat_keys = ["Structured", "Qualitative", "Hybrid"]
    if cat_data:
        h1_dense = [cat_data.get(k, {}).get("ChromaDB Base Vector", {}).get("hit@1", 0.0) for k in cat_keys]
        h1_fts5 = [cat_data.get(k, {}).get("FTS5 Lexical Search (BM25)", {}).get("hit@1", 0.0) for k in cat_keys]
        h1_cross = [cat_data.get(k, {}).get("Reranked Hybrid (Cross-Encoder)", {}).get("hit@1", 0.0) for k in cat_keys]
    else:
        h1_dense = [0.350, 0.450, 0.150]
        h1_fts5 = [0.650, 0.600, 0.150]
        h1_cross = [0.900, 0.650, 0.600]

    x = np.arange(len(categories))
    width = 0.24

    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    fig.patch.set_facecolor(theme["bg"])
    _style_axes(ax, theme, "y")

    series = [
        (-1, h1_dense, "ChromaDB Base Vector (Dense)", theme["dense"]),
        (0, h1_fts5, "SQLite FTS5 Lexical (BM25)", theme["fts5"]),
        (1, h1_cross, "Reranked Hybrid (Cross-Encoder)", theme["cross"]),
    ]
    for offset, vals, label, color in series:
        rects = ax.bar(
            x + offset * width,
            vals,
            width,
            label=label,
            color=color,
            edgecolor=theme["edge"],
            linewidth=0.6,
            zorder=3,
        )
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="600",
                color=theme["text"],
            )

    ax.set_ylabel("Hit@1 Score (0.00 - 1.00)", fontsize=10, fontweight="600", color=theme["text"], labelpad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.0, fontweight="600", color=theme["text"])
    ax.set_ylim(0, 1.12)
    ax.set_xlim(-0.56, len(categories) - 0.44)

    legend = ax.legend(
        frameon=True,
        facecolor=theme["panel"],
        edgecolor=theme["spine"],
        fontsize=8.6,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
    )
    for txt in legend.get_texts():
        txt.set_color(theme["text"])

    fig.suptitle(
        "Stratified Retrieval Performance by Query Category",
        fontsize=12.5,
        fontweight="700",
        color=theme["text"],
        y=0.98,
    )
    ax.set_title(
        "Cross-Encoder delivers 4x Hit@1 lift on multi-constraint hybrid queries (0.15 → 0.60)",
        fontsize=8.6,
        color=theme["muted"],
        pad=10,
    )

    path = _save(fig, "retrieval_stratified_categories", theme)
    print(f"[3/4] {theme_name}: {path}")


def generate_figure_4_trajectory_matrix(theme_name: str, theme: dict):
    """Figure 4: Agent Routing Trajectory Matrix."""
    tool_columns = [
        "carrier_sql_query",
        "carrier_semantic_search",
        "freight_class_calculator",
        "check_fmcsa_authority",
        "web_search",
        "No Tool (Refusal)",
    ]

    results_path = os.path.join(project_root, "data", "trajectory_results.json")
    measured = None
    if os.path.exists(results_path):
        with open(results_path, encoding="utf-8") as f:
            measured = json.load(f).get("cases")

    if measured:
        type_order = []
        for rec in measured:
            t = rec.get("type", "Unknown")
            if t not in type_order:
                type_order.append(t)
        matrix = np.zeros((len(type_order), len(tool_columns)), dtype=int)
        row_counts = dict.fromkeys(type_order, 0)
        for rec in measured:
            t = rec.get("type", "Unknown")
            i = type_order.index(t)
            row_counts[t] += 1
            called = set(rec.get("called_tools", []))
            hit_any = False
            for j, tc in enumerate(tool_columns[:-1]):
                if tc in called:
                    matrix[i, j] += 1
                    hit_any = True
            if not hit_any:
                matrix[i, -1] += 1
        labels_in = [f"{t} (n={row_counts[t]})" for t in type_order]
        matrix_source = "Measured routing outcomes"
        total = len(measured)
    else:
        from tests.evaluate_agent_trajectories import TRAJECTORY_CASES

        type_order = []
        for case in TRAJECTORY_CASES:
            if case["type"] not in type_order:
                type_order.append(case["type"])
        matrix = np.zeros((len(type_order), len(tool_columns)), dtype=int)
        row_counts = {}
        for case in TRAJECTORY_CASES:
            i = type_order.index(case["type"])
            row_counts[case["type"]] = row_counts.get(case["type"], 0) + 1
            tool = case.get("expected_tool")
            if tool and tool in tool_columns:
                matrix[i, tool_columns.index(tool)] += 1
            else:
                matrix[i, -1] += 1
        labels_in = [f"{t} (n={row_counts[t]})" for t in type_order]
        matrix_source = "Illustrative expected routing"
        total = len(TRAJECTORY_CASES)

    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(10.8, 6.1))
    fig.patch.set_facecolor(theme["bg"])
    ax.set_facecolor(theme["panel"])

    pct_matrix = np.zeros_like(matrix, dtype=float)
    for i in range(len(labels_in)):
        row_total = max(row_counts[type_order[i]], 1)
        pct_matrix[i, :] = (matrix[i, :] / row_total) * 100.0

    cmap = (
        mcolors.LinearSegmentedColormap.from_list("fiq_dark", ["#161b22", "#1f6feb", "#38bdf8"])
        if theme_name == "dark"
        else mcolors.LinearSegmentedColormap.from_list("fiq_light", ["#f8fafc", "#bae6fd", "#0284c7"])
    )
    ax.imshow(pct_matrix, cmap=cmap, vmin=0, vmax=100, aspect="auto")

    for i in range(len(labels_in)):
        for j in range(len(tool_columns)):
            val = matrix[i, j]
            if val > 0:
                pct = pct_matrix[i, j]
                txt_color = "#0d1117" if theme_name == "dark" and pct >= 55 else ("#ffffff" if pct >= 55 else theme["text"])
                ax.text(
                    j,
                    i,
                    f"{val}\n({pct:.0f}%)",
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    fontweight="700",
                    color=txt_color,
                )

    ax.set_xticks(np.arange(-0.5, len(tool_columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels_in), 1), minor=True)
    ax.grid(which="minor", color=theme["bg"], linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xticks(np.arange(len(tool_columns)))
    ax.set_yticks(np.arange(len(labels_in)))
    ax.set_xticklabels(tool_columns, fontsize=8.4, fontweight="600", color=theme["text"], rotation=22, ha="right")
    ax.set_yticklabels(labels_in, fontsize=8.6, fontweight="600", color=theme["text"])
    ax.tick_params(colors=theme["muted"])

    ax.set_xlabel("Selected Tool / Output Action", fontsize=9.8, fontweight="600", color=theme["text"], labelpad=8)
    ax.set_ylabel("Evaluated Intent / Guardrail Category", fontsize=9.8, fontweight="600", color=theme["text"], labelpad=8)

    for spine in ax.spines.values():
        spine.set_color(theme["spine"])
        spine.set_linewidth(0.9)

    fig.suptitle(
        f"Agent Routing Trajectory Matrix ({matrix_source}, N={total})",
        fontsize=12.2,
        fontweight="700",
        color=theme["text"],
        y=0.98,
    )
    ax.set_title(
        "Single-case rows (n=1) are guardrail smoke checks, not statistical error-rate estimates",
        fontsize=8.5,
        color=theme["muted"],
        pad=10,
    )

    path = _save(fig, "agent_trajectory_matrix", theme)
    print(f"[4/4] {theme_name}: {path}")


def main():
    print("Generating FreightIQ publication figures (light + dark pairs)...")
    for theme_name, theme in THEMES.items():
        generate_figure_1_retrieval_benchmark(theme_name, theme)
        generate_figure_2_latency_tradeoff(theme_name, theme)
        generate_figure_3_stratified_categories(theme_name, theme)
        generate_figure_4_trajectory_matrix(theme_name, theme)
    print(f"Done. Saved 8 figures (4 light + 4 dark) in: {out_dir}")


if __name__ == "__main__":
    main()
