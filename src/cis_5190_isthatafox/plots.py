"""Report figures (PDF + 300 DPI PNG) in `results/v2/figures/`, every number read from `results/v2/` or `data/v2/`.

Each figure is drawn at print width (7.2 in), so its text keeps its point size on the page. Includes the
mandatory Project B line chart with the official baseline (`fig1`).

Run: `uv run --no-sync --with matplotlib python -m cis_5190_isthatafox.plots [fig1 fig2 fig3 fig4 fig5]`.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

from .paths import DATA, FIGURES, FOLDS_CSV, RESULTS

WIDTH = 7.2
INK, MUTED = "#222222", "#555555"
MODEL_ORDER = ["official_baseline", "tfidf_lr", "crc32_ngram", "electra_small", "hybrid"]
MODEL_STYLE = {
    "official_baseline": dict(label="Official baseline", color="#6E6E6E", marker="s", ls="--", lw=1.3),
    "tfidf_lr": dict(label="TF-IDF + LR", color="#E69F00", marker="^", ls="-.", lw=1.3),
    "crc32_ngram": dict(label="Hashed n-gram", color="#0072B2", marker="D", ls="-", lw=1.4),
    "electra_small": dict(label="ELECTRA-small × 2", color="#009E73", marker="v", ls="-", lw=1.4),
    "hybrid": dict(label="Hybrid (ours)", color="#D55E00", marker="o", ls="-", lw=1.9),
}
DATASET_STYLE = {  # the three datasets of the alignment figure
    "url_train": dict(label="Sample training data", color="#2B5C8F"),
    "train_unaligned_30k": dict(label="Uniform 30k", color="#E15759"),
    "train_aligned_30k": dict(label="Aligned 30k", color="#59A14F"),
}
STREAMS = {  # (label, content_type) -> bar label
    ("FoxNews", "article"): "Fox\narticle",
    ("FoxNews", "liveblog"): "Fox\nlive blog",
    ("NBC", "article"): "NBC\narticle",
    ("NBC", "video"): "NBC\nvideo",
    ("NBC", "select"): "NBC\nselect",
    ("NBC", "slideshow"): "NBC\nslideshow",
    ("NBC", "election"): "NBC\nelection",
}
FINALISTS = {"+aligned_30k": "30k", "+aligned_60k": "60k"}


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.5,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.fontsize": 6.6,
        "legend.frameon": False,
        "lines.markersize": 4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def _save(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.pdf")
    fig.savefig(FIGURES / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {FIGURES / stem}.{{pdf,png}}")


def plot_fig1_scaling_and_iteration() -> None:
    """Mandatory line charts: (a) model iteration from the official baseline, (b) accuracy against training rows.

    Points are means over the golden 5 folds. Error bars in (a) and shaded bands in (b) are +-1 standard deviation
    over those 5 folds. Open markers in (b) are the class-balanced blind crawl of the same size as aligned +30k.
    "Sample" is the course's sample training data (`url_train`).
    """
    by_run = pd.read_csv(RESULTS / "metrics.csv").groupby(["data_variant", "model"])
    agg = by_run.agg(n_train=("n_train", "first"), mean=("acc", "mean"), std=("acc", "std"))
    agg[["mean", "std"]] *= 100
    low, high = (agg["mean"] - agg["std"]).min() - 2.5, (agg["mean"] + agg["std"]).max() + 1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)

    stages = ["Official\nbaseline", "TF-IDF\n+ LR", "Hashed\nn-gram", "ELECTRA\n-small × 2", "Hybrid\n(ours)"]
    scales = [
        ("url_train_4.8k", "Sample only (4.8k)", "#4E79A7", "o", "--"),
        ("+aligned_30k", "+30k aligned", "#59A14F", "D", "-"),
        ("+aligned_60k", "+60k aligned", "#D55E00", "s", "-"),
    ]
    xs = np.arange(len(MODEL_ORDER))
    for offset, (variant, label, color, marker, ls) in zip((-0.07, 0, 0.07), scales):
        rows = agg.loc[variant].loc[MODEL_ORDER]
        style = dict(label=label, color=color, marker=marker, ls=ls, lw=1.4, capsize=2, elinewidth=0.8)
        ax1.errorbar(xs + offset, rows["mean"], yerr=rows["std"], **style)
    ax1.set_xticks(xs, stages)
    ax1.set_ylabel("5-fold accuracy (%)")
    ax1.set_title("(a) Model iteration")
    ax1.set_ylim(low, high)
    ax1.legend(loc="lower right", title="Training data", title_fontsize=6.6)

    nested = ["url_train_4.8k", "+aligned_15k", "+aligned_30k", "+aligned_60k"]
    for model in MODEL_ORDER:
        style = MODEL_STYLE[model]
        rows = agg.xs(model, level="model").loc[nested]
        ax2.plot(rows.n_train, rows["mean"], **style)
        band = (rows["mean"] - rows["std"], rows["mean"] + rows["std"])
        ax2.fill_between(rows.n_train, *band, color=style["color"], alpha=0.10, lw=0)
        blind, aligned = agg.loc[("+unaligned_30k", model)], agg.loc[("+aligned_30k", model)]
        ax2.plot([blind.n_train] * 2, [blind["mean"], aligned["mean"]], color=style["color"], ls=":", lw=0.9)
        ax2.plot(blind.n_train, blind["mean"], marker=style["marker"], mfc="white", mec=style["color"], mew=1.0, ls="")
    ax2.plot([], [], marker="o", mfc="white", mec=MUTED, mew=1.0, ls="", label="Uniform (+30k)")
    ax2.set_xscale("log")
    ticks = agg.xs("hybrid", level="model").n_train[nested]
    ax2.set_xticks(ticks, ["Sample\n(4.8k)", "+15k", "+30k", "+60k"])
    ax2.minorticks_off()
    ax2.set_xlabel("Training data: sample + aligned crawl")
    ax2.set_title("(b) Training-set size")
    ax2.legend(loc="lower right", fontsize=6.4, labelspacing=0.35)
    fig.tight_layout(w_pad=1.2)
    _save(fig, "fig1_model_scaling_lines")


def plot_fig2_dataset_alignment() -> None:
    """Datasets: how a blind crawl and the aligned sample compare with `url_train`, by source stream and by month.

    Shares are within an outlet, over the rows whose stream (a) or month (b) is known; (b) shows the months from
    2023 on, with the post-2025 hedge window shaded. The matching total variation distances are the
    `tvd_content_type` and `tvd_month` columns of `results/v2/dataset_alignment.csv`.
    """
    frames = {name: pd.read_csv(DATA / f"{name}.csv") for name in DATASET_STYLE if name != "url_train"}
    frames = {"url_train": pd.read_csv(DATA / "url_train_months.csv"), **frames}
    fig = plt.figure(figsize=(WIDTH, 3.1))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.4, 1), hspace=0.2, wspace=0.2, top=0.86)
    ax1, months = fig.add_subplot(grid[:, 0]), [fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])]

    xs, width = np.arange(len(STREAMS)), 0.27
    for offset, (name, style) in zip((-width, 0, width), DATASET_STYLE.items()):
        share = 100 * frames[name].groupby("label").content_type.value_counts(normalize=True)
        heights = share.reindex(list(STREAMS), fill_value=0).to_numpy()
        ax1.bar(xs + offset, heights, width=width - 0.03, **style)
    ax1.set_xticks(xs, STREAMS.values(), fontsize=6)
    ax1.set_ylabel("Share of the outlet's rows (%)")
    ax1.grid(axis="x", visible=False)
    ax1.set_title("(a) Source streams")
    fig.legend(*ax1.get_legend_handles_labels(), loc="upper center", ncols=3, fontsize=7)

    span = pd.period_range("2023-01", "2026-10", freq="M").astype(str)
    hedge_from = list(span).index("2025-12")
    for ax, label, outlet in zip(months, ("FoxNews", "NBC"), ("Fox", "NBC")):
        ax.axvspan(hedge_from - 0.5, len(span) - 0.5, color="#FFF2CC", lw=0)
        for name, style in DATASET_STYLE.items():
            share = 100 * frames[name][frames[name].label == label].month.value_counts(normalize=True)
            ax.plot(share.reindex(span, fill_value=0).to_numpy(), color=style["color"], lw=1.1)
        ax.set_xlim(-0.5, len(span) - 0.5)
        ax.set_ylabel(f"{outlet} rows (%)")
    months[0].set_title("(b) Months")
    months[0].set_xticks([])
    years = [at for at, month in enumerate(span) if month.endswith("-01")]
    months[1].set_xticks(years, [span[at][:4] for at in years])
    _save(fig, "fig2_dataset_alignment")


def plot_fig3_cms_artifacts() -> None:
    """Analysis: (a) NBC's 70-character slug cut-off, (b) accuracy as known CMS artifacts are removed (4.8k only).

    Error bars are +-1 standard deviation over the golden 5 folds.
    """
    folds = pd.read_csv(FOLDS_CSV)
    cms = pd.read_csv(RESULTS / "ablation_cms.csv")
    core = folds.masked_slug.str.lstrip("/")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 3.0))

    xs = np.arange(15, 121)
    for outlet, name, color in (("FoxNews", "Fox", "#C0392B"), ("NBC", "NBC", "#1F618D")):
        lengths = core[folds.label == outlet].str.len()
        share = 100 * lengths.value_counts().reindex(xs, fill_value=0) / len(lengths)
        ax1.plot(xs, share, label=name, color=color, lw=1.2)
        ax1.fill_between(xs, 0, share, color=color, alpha=0.12, lw=0)
    ax1.set_xlim(15, 120)
    ax1.set_ylim(0)
    ax1.set_xlabel("Masked slug length (characters)")
    ax1.set_ylabel("Share of the outlet's slugs (%)")
    ax1.set_title("(a) Slug length")
    ax1.legend(loc="upper left")

    regimes = {
        "1_raw_slug": "Raw slug",
        "2_no_apostrophe": "− apostrophe split",
        "3_no_cms_artifacts": "− length cues",
    }
    agg = 100 * cms.groupby(["model", "regime"]).acc.agg(["mean", "std"])
    for offset, model in zip(np.linspace(-0.08, 0.08, len(MODEL_ORDER)), MODEL_ORDER):
        style = MODEL_STYLE[model] | {"label": MODEL_STYLE[model]["label"].replace(" × 2", "")}  # one seed here
        rows = agg.loc[model].loc[list(regimes)]
        xs = np.arange(len(regimes)) + offset
        ax2.errorbar(xs, rows["mean"], yerr=rows["std"], capsize=2, elinewidth=0.8, **style)
    ax2.set_xticks(range(len(regimes)), regimes.values())
    ax2.set_xlim(-0.3, len(regimes) - 0.7)
    ax2.set_ylim((agg["mean"] - agg["std"]).min() - 7.5)  # room for the legend under the lowest line
    ax2.set_ylabel("5-fold accuracy (%)")
    ax2.set_title("(b) Removing CMS artifacts")
    ax2.legend(loc="lower left")
    fig.tight_layout(w_pad=1.5)
    _save(fig, "fig3_cms_artifacts")


def plot_fig4_sections() -> None:
    """Analysis: out-of-fold accuracy per `url_train` section, one figure per candidate final training set.

    Each row is one section with at least 45 `url_train` rows; `news + us-news` merges NBC's two general-news
    sections. All three models of a figure were trained on the same data variant.
    """
    table = pd.read_csv(RESULTS / "section_breakdown.csv")
    for variant, size in FINALISTS.items():
        rows = table[table.data_variant == variant].sort_values("hybrid").reset_index(drop=True)
        outlet = np.select([rows.nbc_share == 0, rows.nbc_share == 1], ["Fox", "NBC"], "both")
        fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
        ys = np.arange(len(rows))
        shown = 100 * rows[["official_baseline", "crc32_ngram", "hybrid"]]
        ax.hlines(ys, shown.min(axis=1), shown.max(axis=1), color="#CFCFCF", lw=0.8, zorder=1)
        for model in shown:
            style = MODEL_STYLE[model] | {"ls": "", "ms": 4}
            ax.plot(shown[model], ys, **style)
        ax.set_yticks(ys, [f"{name}  ({who}, n={n})" for name, who, n in zip(rows.section, outlet, rows.n)], fontsize=6.4)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlabel("5-fold out-of-fold accuracy (%)")
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
        fig.tight_layout()
        _save(fig, f"fig4_sections_{size}")


def plot_fig5_model_architecture() -> None:
    """Model design: one masked slug traced left to right through both branches of the submitted model to its label.

    Each branch is a dashed panel: white columns hold strings, grids hold numbers and solid bars are learned modules.
    The example is a real NBC row of the sample data. Its features, tokens and label are the model's, and the lit rows
    of the weight matrix keep the order of the real bucket indices. Drawn at print width (7.2 in) on a 100 x 30.4 grid
    of 0.072 in squares, with math set in Computer Modern.
    """
    blue, green, orange = (MODEL_STYLE[name]["color"] for name in ("crc32_ngram", "electra_small", "hybrid"))
    slate, steel, pale_blue, pale_green = "#3F4650", "#A9AFB8", "#C6DFF0", "#C9EBDD"
    column, top, bottom, mid = 19.5, 23.05, 7.55, 15.3  # left edge of the string columns, and three centre lines
    more = r"$\cdots$"

    with plt.rc_context({"mathtext.fontset": "cm"}):
        fig = plt.figure(figsize=(7.2, 2.1888))
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 100), ylim=(0, 30.4))
        ax.axis("off")

        def cell(x: float, y: float, w: float, h: float, fc: str, ec: str = slate, lw: float = 0.45, **style) -> None:
            ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, **style))

        def rounded(x: float, y: float, w: float, h: float, fc: str, ec: str, radius: float = 0.5, **style) -> None:
            shape = f"round,pad=0,rounding_size={radius}"
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=shape, fc=fc, ec=ec, **{"lw": 0.7} | style))

        def write(x: float, y: float, text: str, size: float = 5.6, color: str = INK, **style) -> None:
            ax.text(x, y, text, fontsize=size, color=color, **{"ha": "center", "va": "center"} | style)

        def block_arrow(x: float, y: float, length: float = 2.6) -> None:
            neck = x + length - 1.15
            outline = [(x, y - 0.42), (neck, y - 0.42), (neck, y - 0.95), (x + length, y), (neck, y + 0.95),
                       (neck, y + 0.42), (x, y + 0.42)]
            ax.add_patch(Polygon(outline, fc=steel, ec="none"))

        def thread(start: tuple[float, float], end: tuple[float, float], color: str) -> None:
            ax.plot(*zip(start, end), color=color, lw=0.55, ls=(0, (1, 1.5)), zorder=1)

        def pointer(start: tuple[float, float], end: tuple[float, float], color: str = INK) -> None:
            head = dict(arrowstyle="-|>", color=color, lw=0.55, shrinkA=0, shrinkB=0, mutation_scale=4.5)
            ax.annotate("", xy=end, xytext=start, arrowprops=head)

        def bar(x: float, y: float, w: float, h: float, fc: str, text: str, size: float = 5.4) -> None:
            rounded(x, y, w, h, fc, "none")
            write(x + w / 2, y + h / 2, text, size, "white", rotation=90, fontweight="bold")

        def node(x: float, y: float, symbol: str, below: str, color: str, size: float) -> None:
            ax.add_patch(Circle((x, y), 1.7, fc="white", ec=color, lw=0.9))
            write(x, y, symbol, size)
            write(x, y - 3.15, below, 5.4, MUTED, linespacing=1.1)

        # input: the slug feeds both branches
        rounded(0.3, 0.15, 4.4, 30.1, slate, "none", 0.7)
        write(1.75, mid, "masked URL slug $x$", 5.6, "#C9CED6", rotation=90)
        write(3.35, mid, "/facebook-weighs-trump-s-return", 6.0, "white", rotation=90)
        for y, color, tint, name in ((top, blue, "#EEF5FB", "Hashed n-gram branch"),
                                     (bottom, green, "#ECF7F2", "ELECTRA-small branch")):
            block_arrow(5.3, y)
            rounded(8.5, y - 7.4, 66.5, 14.6, tint, color, 0.8, ls=(0, (4, 2.5)))
            write(9.6, y + 6.2, name, 6.8, color, ha="left", fontweight="bold")

        # hashed n-gram branch: three feature groups, each hashed to rows of W, then summed with group normalization
        groups = (
            ("word 1–3-grams", "$G_1$", ("trump", "trump s", more)),
            ("char 3–5-grams", "$G_2$", ("fac", "eturn", more)),
            ("length", "$G_3$", ("5 words", "30 chars")),
        )
        table, picked, y = 37.4, 50.6, top + 5.25  # left edges of W and of its selected rows; the top of the stage
        pitch = 10.5 / 16  # W is drawn with 16 rows
        lit = iter((8, 10, 1, 4, 15, 13))  # the rows that the six features light, in real bucket order
        for name, symbol, features in groups:
            group_top = y
            for feature in features:
                height = 0.84 if feature == more else 1.353
                y -= height
                cell(column, y, 7.8, height, "white")
                write(column + 3.9, y + height / 2, feature, 5.6)
                if feature == more:
                    write(picked + 2.4, y + height / 2, more, 5.6)
                    continue
                row = top + 5.25 - pitch * (next(lit) + 0.5)
                thread((column + 7.8, y + height / 2), (table, row), blue)
                thread((table + 4.8, row), (picked, y + height / 2), blue)
                cell(table, row - pitch / 2, 4.8, pitch, blue, "none")
                for x in (picked, picked + 2.4):
                    cell(x, y, 2.4, height, blue, "white", 0.4)
            cell(picked, y, 4.8, group_top - y, "none", blue, 0.5, zorder=3)
            centre = (group_top + y) / 2
            write(column - 0.7, centre + 0.62, name, 5.6, ha="right")
            write(column - 0.7, centre - 0.66, symbol, 6.0, MUTED, ha="right")
            ax.plot([55.8, 56.3, 56.3, 55.8], [group_top, group_top, y, y], color=INK, lw=0.55)
            ax.plot([56.3, 62.4], [centre, centre], color=INK, lw=0.55)
            write(59.4, centre + 0.85, f"$1/\\sqrt{{|{symbol[1:-1]}|}}$", 5.6, MUTED)
            reach = np.hypot(71.5 - 62.4, top - centre)
            pointer((62.4, centre), (71.5 - 1.7 * (71.5 - 62.4) / reach, top - 1.7 * (top - centre) / reach))
            y -= 0.35
        for row in range(16):
            for x in (table, table + 2.4):
                cell(x, top + 5.25 - pitch * (row + 1), 2.4, pitch, "none", blue, 0.4, zorder=3)
        ax.text(32.4, top, "hash $h$", fontsize=5.6, ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.5", fc="white", ec=blue, lw=0.5))
        write(table + 1.2, top + 5.85, "Fox", 5.2, MUTED)
        write(table + 3.6, top + 5.85, "NBC", 5.2, MUTED)
        write(table + 2.4, top - 6.3, r"$\mathbf{W} \in \mathbb{R}^{2^{20} \times 2}$", 6.0, MUTED)
        write(picked + 2.4, top - 6.3, "selected rows", 5.6, MUTED)
        node(71.5, top, r"$\Sigma$", "normalized\nsum", blue, 7.6)

        # ELECTRA-small branch: tokens, embeddings, twelve layers (two seeds deep), the [CLS] state and its head
        tokens = ("[CLS]", "facebook", "weighs", "trump", "s", "return", "[SEP]")
        write(column - 0.7, bottom, "WordPiece\ntokens", 5.6, ha="right", linespacing=1.25)
        for row, token in enumerate(tokens):
            y = bottom + 3.75 - 1.5 * row
            cell(column, y, 7.8, 1.5, pale_green if row == 0 else "white")
            write(column + 3.9, y + 0.75, token, 5.6)
            for i in range(6):
                cell(30.9 + 0.8 * i, y, 0.8, 1.5, pale_green, green, 0.35)
                cell(55.4 + 0.8 * i, y, 0.8, 1.5, green if row == 0 else "#EEF8F3", "white" if row == 0 else green, 0.35)
        block_arrow(27.9, bottom, 2.4)
        block_arrow(36.3, bottom, 2.4)
        for x, name in ((39.3, "layer 1"), (42.8, "layer 2"), (48.7, "layer 12"), (64.0, "head")):
            rounded(x + 0.5, bottom - 4.75, 2.6, 10, "#8FD3BF", "none")  # the second seed, behind the first
            bar(x, bottom - 5.25, 2.6, 10, "#00694D" if name == "head" else green, name)
        write(47.3, bottom, r"$\cdots$", 7.0)
        block_arrow(52.4, bottom, 2.4)
        thread((60.2, bottom + 5.25), (64.0, bottom + 4.75), green)
        thread((60.2, bottom + 3.75), (64.0, bottom - 5.25), green)
        pointer((67.3, bottom), (69.8, bottom))
        node(71.5, bottom, "mean", "of 2\nseeds", green, 5.0)
        write(33.3, bottom - 6.3, "embeddings", 5.6, MUTED)
        write(45.8, bottom - 6.3, "12 Transformer layers", 5.6, MUTED)
        write(57.8, bottom - 6.3, "[CLS] state", 5.6, MUTED)

        # fusion and output
        for y, color, tint, symbol, name in ((top, blue, pale_blue, "$z_N$", "n-gram margin"),
                                             (bottom, green, pale_green, "$z_E$", "encoder margin")):
            block_arrow(75.6, y)
            rounded(78.8, y - 1.8, 3.6, 3.6, tint, color, 0.6, lw=0.8)
            write(80.6, y, symbol, 7.0)
            write(80.6, y - 2.9, name, 5.6, MUTED)
            block_arrow(83.0, y)
        bar(86.2, 4.4, 4.4, 21.8, orange, "Linear fusion", 6.6)
        write(88.4, 2.5, "$z = w_1 z_E + w_2 z_N + b$", 6.2)
        block_arrow(91.2, mid)
        write(97.0, mid + 4.9, r"outlet $\hat{y}$", 5.6, MUTED)
        for y, name, rule, fc, ec, color in ((mid + 2.6, "NBC", r"$z \geq 0$", INK, INK, "white"),
                                             (mid - 1.7, "Fox", "$z < 0$", "white", steel, MUTED)):
            rounded(95.0, y - 0.95, 4.0, 1.9, fc, ec, 0.5)
            write(97.0, y, name, 5.8, color, fontweight="bold" if fc == INK else "normal")
            write(97.0, y - 1.75, rule, 5.6, INK if fc == INK else MUTED)
        _save(fig, "fig5_model_architecture")


FIGURES_BY_NAME = {
    "fig1": plot_fig1_scaling_and_iteration,
    "fig2": plot_fig2_dataset_alignment,
    "fig3": plot_fig3_cms_artifacts,
    "fig4": plot_fig4_sections,
    "fig5": plot_fig5_model_architecture,
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m cis_5190_isthatafox.plots", description=__doc__)
    parser.add_argument("figures", nargs="*", default=list(FIGURES_BY_NAME), help="figures to draw (default: all)")
    _setup_rc()
    for name in parser.parse_args().figures:
        FIGURES_BY_NAME[name]()


if __name__ == "__main__":
    main()
