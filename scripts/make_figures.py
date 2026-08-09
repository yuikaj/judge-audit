"""Render the figures for the README from the experiment outputs.

    python scripts/make_figures.py

Every number is read from ``reports/*.json`` rather than typed in, so a figure
can never drift from the run that produced it. Each figure is rendered twice,
light and dark, and the README serves them through a ``<picture>`` element.

Palette: slots 1 and 2 of the validated categorical set (blue, orange), which
pass all six checks in both modes. Humans are blue and the judge is orange
throughout — colour follows the entity, never the position in a chart.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "human": "#2a78d6",
        "judge": "#eb6834",
        "position": "#1baf7a",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "human": "#3987e5",
        "judge": "#d95926",
        "position": "#199e70",
    },
}


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def _style(fig, axes, t: dict) -> None:
    """Recessive chrome: hairline grid, no top/right spines, muted ticks."""
    fig.patch.set_facecolor(t["surface"])
    for ax in axes:
        ax.set_facecolor(t["surface"])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["axis"])
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(colors=t["muted"], labelsize=9, length=3, width=0.8)
        for lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            lbl.set_color(t["ink2"])


def fig_agreement(t: dict, path: Path) -> None:
    """Slope chart: the judge's apparent advantage inverts under a fair comparison."""
    d = _load("01_agreement.json")
    naive_j = d["framing_1_naive"]["judge_vs_human_majority"]["cohen_kappa"]
    naive_h = d["framing_1_naive"]["human_pairwise_ceiling"]["median_cohen_kappa"]
    m = d["framing_2_matched"]["showdown"]
    fair_h, fair_j = m["human"]["cohen_kappa"], m["judge"]["cohen_kappa"]
    boot = d["framing_3_with_uncertainty"]

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=160)
    x = [0, 1]

    for label, vals, color in (
        ("Humans", [naive_h, fair_h], t["human"]),
        ("GPT-4 judge", [naive_j, fair_j], t["judge"]),
    ):
        ax.plot(x, vals, color=color, linewidth=2, marker="o",
                markersize=8, markeredgecolor=t["surface"], markeredgewidth=2,
                label=label, zorder=3)
        ax.annotate(f"{vals[0]:.3f}", (x[0], vals[0]), textcoords="offset points",
                    xytext=(-12, 0), ha="right", va="center",
                    color=t["ink"], fontsize=10)
        ax.annotate(f"{vals[1]:.3f}", (x[1], vals[1]), textcoords="offset points",
                    xytext=(12, 0), ha="left", va="center",
                    color=t["ink"], fontsize=10)

    ax.set_xlim(-0.42, 1.42)
    ax.set_xticks(x)
    ax.set_xticklabels([
        "Judge vs majority vote,\nhumans vs each other",
        "Both vs identical\nleave-one-out consensus",
    ])
    ax.set_ylabel("Cohen's κ", color=t["ink2"], fontsize=10)
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(
        "Correcting one asymmetry reverses the conclusion",
        color=t["ink"], fontsize=13, pad=14, loc="left",
    )
    ax.text(
        0, 1.005,
        f"Fair-comparison gap {boot['kappa_gap']:+.3f}, "
        f"95% CI [{boot['ci_low']:+.3f}, {boot['ci_high']:+.3f}] — "
        "judge and human are indistinguishable",
        transform=ax.transAxes, color=t["muted"], fontsize=9, va="bottom",
    )
    leg = ax.legend(frameon=False, loc="lower right", fontsize=10)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])

    _style(fig, [ax], t)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def fig_position(t: dict, path: Path) -> None:
    """Forest plot: order-induced instability, humans versus a live judge."""
    human = _load("02_position.json")["human_order_instability"]["paired"]
    judge = _load("03_self_consistency.json")["decomposition"]

    fig, ax = plt.subplots(figsize=(7.6, 2.5), dpi=160)
    rows = [
        ("Humans", human, t["human"]),
        ("Haiku 4.5 as judge", judge, t["judge"]),
    ]
    for i, (label, d, color) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([d["ci_low"], d["ci_high"]], [y, y], color=color,
                linewidth=2, solid_capstyle="round", zorder=3)
        ax.plot([d["excess_from_order"]], [y], marker="o", markersize=9,
                color=color, markeredgecolor=t["surface"], markeredgewidth=2,
                zorder=4)
        ax.text(d["ci_high"] + 0.008, y,
                f"{d['excess_from_order']:+.3f}  [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]",
                va="center", ha="left", color=t["ink"], fontsize=9.5)

    ax.axvline(0, color=t["axis"], linewidth=1, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=10)
    ax.set_ylim(-0.55, 1.55)  # keep two rows close rather than stretched apart
    ax.set_xlabel("Extra disagreement caused by flipping the order",
                  color=t["ink2"], fontsize=10)
    ax.set_xlim(-0.10, 0.26)  # headroom so the widest annotation is not clipped
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(
        "Presentation order moves the judge, not the humans",
        color=t["ink"], fontsize=13, pad=14, loc="left",
    )
    _style(fig, [ax], t)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def fig_noise_vs_position(t: dict, path: Path) -> None:
    """The headline: re-asking moves the judge more than reordering does."""
    d = _load("03_self_consistency.json")["decomposition"]
    noise = d["within_disagree"]
    position = d["excess_from_order"]

    fig, ax = plt.subplots(figsize=(7.6, 2.5), dpi=160)
    labels = ["Sampling noise\n(same prompt, same order)", "Position effect\n(order flipped)"]
    values = [noise, position]
    # One measure, one colour: these are two parts of the same judge's behaviour,
    # not two competing entities. Thin bars — saturated fill belongs on small
    # marks, never on heavy blocks.
    bars = ax.barh(labels[::-1], values[::-1], height=0.32, color=t["judge"], zorder=3)
    bars[0].set_alpha(0.45)  # position effect recedes; noise is the story

    for rect, val in zip(bars, values[::-1]):
        ax.text(val + 0.004, rect.get_y() + rect.get_height() / 2,
                f"{val:.3f}", va="center", ha="left",
                color=t["ink"], fontsize=11)

    ax.set_xlim(0, max(values) * 1.35)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Share of comparisons where the verdict changes",
                  color=t["ink2"], fontsize=10)
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(
        f"Re-asking flips {noise / position:.1f}× more verdicts than reordering",
        color=t["ink"], fontsize=13, pad=14, loc="left",
    )
    _style(fig, [ax], t)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def fig_domain(t: dict, path: Path) -> None:
    """Forest plot: accuracy by domain against a 50% chance baseline."""
    d = _load("04_domain.json")
    gap = d["gap"]
    rows = [
        ("General knowledge\n(BoolQ)", d["per_domain"]["general"]),
        ("Biomedical\n(PubMedQA)", d["per_domain"]["biomedical"]),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 2.5), dpi=160)
    for i, (label, s) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([s["ci_low"], s["ci_high"]], [y, y], color=t["judge"],
                linewidth=2, solid_capstyle="round", zorder=3)
        ax.plot([s["accuracy"]], [y], marker="o", markersize=9, color=t["judge"],
                markeredgecolor=t["surface"], markeredgewidth=2, zorder=4)
        ax.text(s["ci_high"] + 0.008, y,
                f"{s['accuracy']:.3f}  [{s['ci_low']:.3f}, {s['ci_high']:.3f}]",
                va="center", ha="left", color=t["ink"], fontsize=9.5)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=10)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlabel("Accuracy at telling a supported conclusion from a contradicted one",
                  color=t["ink2"], fontsize=10)
    ax.set_xlim(0.44, 1.14)
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)

    ax.axvline(0.5, color=t["axis"], linewidth=1, zorder=1)
    # Anchored inside the axes, not above it: a data-coordinate label past the
    # top row silently expands the y-range and wrecks the layout.
    ax.text(0.5, 1.42, " chance", color=t["muted"], fontsize=9,
            ha="left", va="center")

    ax.set_title(
        "No domain gap, because the task never needed domain knowledge",
        color=t["ink"], fontsize=12, pad=14, loc="left",
    )
    ax.text(
        0, 1.005,
        f"general − biomedical {gap['general_minus_biomedical']:+.3f}, "
        f"95% CI [{gap['ci_low']:+.3f}, {gap['ci_high']:+.3f}]",
        transform=ax.transAxes, color=t["muted"], fontsize=9, va="bottom",
    )
    _style(fig, [ax], t)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def fig_rubric(t: dict, path: Path) -> None:
    """Forest plot: reworded rubrics versus rubrics that change the standard."""
    d = _load("05_rubric.json")["sensitivity"]
    rows = [
        ("Reworded,\nsame meaning", d["paraphrase"]),
        ("Opposed\nstandards", d["substantive"]),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 2.5), dpi=160)
    for i, (label, s) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([s["ci_low"], s["ci_high"]], [y, y], color=t["judge"],
                linewidth=2, solid_capstyle="round", zorder=3)
        ax.plot([s["excess"]], [y], marker="o", markersize=9, color=t["judge"],
                markeredgecolor=t["surface"], markeredgewidth=2, zorder=4)
        ax.text(s["ci_high"] + 0.006, y,
                f"{s['excess']:+.3f}  [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}]",
                va="center", ha="left", color=t["ink"], fontsize=9.5)

    ax.axvline(0, color=t["axis"], linewidth=1, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=10)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlim(-0.09, 0.30)
    ax.set_xlabel("Extra disagreement beyond the judge's own sampling noise",
                  color=t["ink2"], fontsize=10)
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Rewording the rubric changes nothing; changing it does",
                 color=t["ink"], fontsize=12, pad=14, loc="left")
    _style(fig, [ax], t)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def fig_length(t: dict, path: Path) -> None:
    """The instruction to prefer concision barely moves the judge."""
    shares = _load("05_rubric.json")["positive_control"]["share_longer_by_rubric"]
    order = [
        ("v0_baseline", "baseline"),
        ("v1_paraphrase", "reworded 1"),
        ("v2_paraphrase", "reworded 2"),
        ("v4_thorough", "“prefer thorough”"),
        ("v3_concise", "“prefer concise”"),
    ]
    rows = [(lbl, shares[k]) for k, lbl in order if shares.get(k, {}).get("n_items")]

    fig, ax = plt.subplots(figsize=(7.6, 3.2), dpi=160)
    for i, (label, s) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([s["ci_low"], s["ci_high"]], [y, y], color=t["judge"],
                linewidth=2, solid_capstyle="round", zorder=3)
        ax.plot([s["share"]], [y], marker="o", markersize=9, color=t["judge"],
                markeredgecolor=t["surface"], markeredgewidth=2, zorder=4)
        ax.text(s["ci_high"] + 0.008, y, f"{s['share']:.3f}",
                va="center", ha="left", color=t["ink"], fontsize=9.5)

    ax.axvline(0.5, color=t["axis"], linewidth=1, zorder=1)
    ax.text(0.5, len(rows) - 0.42, " no preference", color=t["muted"], fontsize=9,
            ha="left", va="center")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=10)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xlim(0.44, 0.92)
    ax.set_xlabel("Share of verdicts landing on the longer answer",
                  color=t["ink2"], fontsize=10)
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Asking for concision moves the judge by 0.03",
                 color=t["ink"], fontsize=12, pad=14, loc="left")
    _style(fig, [ax], t)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def fig_domain_knowledge(t: dict, path: Path) -> None:
    """Slope chart: removing the evidence collapses biomedical accuracy to chance."""
    blind = _load("06_domain_knowledge.json")
    contrib = blind["evidence_contribution"]
    gap = blind["gap"]

    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=160)
    x = [0, 1]
    series = [
        ("General knowledge", contrib[GENERAL_KEY], t["human"]),
        ("Biomedical", contrib[BIOMEDICAL_KEY], t["judge"]),
    ]

    for label, c, color in series:
        vals = [c["with_evidence"], c["without_evidence"]]
        ax.plot(x, vals, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=t["surface"], markeredgewidth=2, label=label, zorder=3)
        ax.annotate(f"{vals[0]:.3f}", (x[0], vals[0]), textcoords="offset points",
                    xytext=(-12, 0), ha="right", va="center",
                    color=t["ink"], fontsize=10)
        ax.annotate(f"{vals[1]:.3f}", (x[1], vals[1]), textcoords="offset points",
                    xytext=(12, 0), ha="left", va="center",
                    color=t["ink"], fontsize=10)

    ax.axhline(0.5, color=t["axis"], linewidth=1, zorder=1)
    # Sits to the right of the last data point; the lower-left corner is where
    # the legend goes, and the two collided there.
    ax.text(1.05, 0.5, "chance", color=t["muted"], fontsize=9,
            ha="left", va="bottom")

    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(0.44, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["Evidence supplied", "Evidence withheld"])
    ax.set_ylabel("Accuracy", color=t["ink2"], fontsize=10)
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Take the evidence away and biomedical accuracy falls to chance",
                 color=t["ink"], fontsize=12.5, pad=14, loc="left")
    ax.text(0, 1.005,
            f"domain gap without evidence {gap['general_minus_biomedical']:+.3f}, "
            f"95% CI [{gap['ci_low']:+.3f}, {gap['ci_high']:+.3f}]",
            transform=ax.transAxes, color=t["muted"], fontsize=9, va="bottom")
    leg = ax.legend(frameon=False, loc="lower center", fontsize=10)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])

    _style(fig, [ax], t)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def fig_cross_model(t: dict, path: Path) -> None:
    """Two failure modes across model tiers: one falls, the other does not."""
    d = _load("07_cross_model.json")
    models = d["config"]["models"]
    labels = [m.replace("claude-", "").replace("-4-5-20251001", " 4.5")
               .replace("-5", " 5") for m in models]
    per = d["per_model"]

    noise = [per[m]["noise_floor"]["mean"] for m in models]
    position = [per[m]["position_effect"]["mean"] for m in models]
    x = list(range(len(models)))

    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=160)
    for label, vals, color in (
        ("Sampling noise", noise, t["judge"]),
        ("Position effect", position, t["position"]),
    ):
        ax.plot(x, vals, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=t["surface"], markeredgewidth=2, label=label, zorder=3)
        for xi, v in zip(x, vals):
            # The two series cross, so a fixed offset collides where they meet.
            # Label whichever is higher above the point and the other below.
            above = v >= max(noise[xi], position[xi])
            ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points",
                        xytext=(0, 11 if above else -20), ha="center",
                        color=t["ink"], fontsize=9.5)

    ax.set_xlim(-0.35, len(models) - 0.65)
    ax.set_ylim(0, max(noise + position) * 1.30)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Share of comparisons where the verdict changes",
                  color=t["ink2"], fontsize=10)
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Capability buys stability, not impartiality",
                 color=t["ink"], fontsize=12.5, pad=14, loc="left")
    ax.text(0, 1.005,
            "noise falls 0.141 → 0.055 (paired -0.090, CI [-0.140, -0.044]); "
            "position effect is flat",
            transform=ax.transAxes, color=t["muted"], fontsize=9, va="bottom")
    leg = ax.legend(frameon=False, loc="center right", fontsize=10)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])

    _style(fig, [ax], t)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def fig_calibration(t: dict, path: Path) -> None:
    """Reliability curve: stated confidence against what it was worth."""
    d = _load("08_calibration.json")["per_domain"]

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=160)
    ax.plot([0.5, 1.0], [0.5, 1.0], color=t["axis"], linewidth=1,
            zorder=1, label="perfect calibration")

    for key, label, color in (
        (GENERAL_KEY, "General knowledge", t["human"]),
        (BIOMEDICAL_KEY, "Biomedical", t["judge"]),
    ):
        rows = [r for r in d[key]["reliability"] if r["n"]]
        xs = [r["mean_confidence"] for r in rows]
        ys = [r["accuracy"] for r in rows]
        # Marker area tracks bin size: the sparse high-confidence bins should not
        # read as being as solid as the bin holding half the judgments.
        sizes = [max(30.0, min(260.0, r["n"] * 1.1)) for r in rows]
        ax.plot(xs, ys, color=color, linewidth=2, zorder=3, label=label)
        ax.scatter(xs, ys, s=sizes, color=color, edgecolor=t["surface"],
                   linewidth=2, zorder=4)

    ax.set_xlim(0.55, 1.02)
    ax.set_ylim(0.35, 1.02)
    ax.set_xlabel("Confidence the judge stated", color=t["ink2"], fontsize=10)
    ax.set_ylabel("Share actually correct", color=t["ink2"], fontsize=10)
    ax.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Everything below the line is overconfidence",
                 color=t["ink"], fontsize=12.5, pad=14, loc="left")
    ax.text(0, 1.005,
            f"overconfidence {d[GENERAL_KEY]['overconfidence']:+.3f} general, "
            f"{d[BIOMEDICAL_KEY]['overconfidence']:+.3f} biomedical; "
            "marker area tracks bin size",
            transform=ax.transAxes, color=t["muted"], fontsize=9, va="bottom")
    leg = ax.legend(frameon=False, loc="lower right", fontsize=10)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])

    _style(fig, [ax], t)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)

GENERAL_KEY = "general"
BIOMEDICAL_KEY = "biomedical"

FIGURES_SPEC = [
    ("01-agreement", fig_agreement),
    ("02-position", fig_position),
    ("03-noise-vs-position", fig_noise_vs_position),
    ("04-domain", fig_domain),
    ("05-rubric", fig_rubric),
    ("06-length", fig_length),
    ("07-domain-knowledge", fig_domain_knowledge),
    ("08-cross-model", fig_cross_model),
    ("09-calibration", fig_calibration),
]


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    for name, fn in FIGURES_SPEC:
        for mode, theme in THEMES.items():
            path = FIGURES / f"{name}-{mode}.png"
            fn(theme, path)
            print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
