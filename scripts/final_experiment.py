"""
final_experiment.py: Run everything and build the tables and figures for the paper.

The final experiment performs the following:
  1. descriptors for every category and seed (extract_descriptors.py)
  2. the eigengap estimate of the number of defect types against a baseline that ignores
     the images (the median k of the other categories) and k-means at the true k
  3. few-shot classification (classify_anomalies.py)
  4. results/final/report.md, CSV tables, figures/few_shot.png and figures/anomaly_maps.png

Steps 1 and 3 are cached. 95% intervals come from resampling categories.

Possible executions:
    uv run scripts/final_experiment.py
    uv run scripts/final_experiment.py --report-only
"""

import argparse
import csv
import sys
from pathlib import Path
from statistics import median_low

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_data import CATEGORIES
from check_model import load_dinov3
from classify_anomalies import METHODS as FEW_SHOT_METHODS
from classify_anomalies import run as run_few_shot
from extract_descriptors import RESULTS_DIR, SEEDS, eigengap, extract_descriptors

N_BOOT = 2000
FEW_SHOT_LABELS = {
    "prototype": "A. no training (frozen DINOv3 prototypes)",
    "prototype_raw": "A'. ablation: A on raw descriptors (no residual)",
    "head": "B. lightweight head (other categories, early-stopped)",
    "head_fixed": "B'. lightweight head (other categories, 3000 episodes)",
    "resnet": "C. fine-tuned ImageNet ResNet-50",
}
# Light-mode categorical slots 1-4 of the reference palette (every series is also labelled).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def cat_means(rows: list[dict], metric: str) -> list[float]:
    """
    Mean of a given metric over the categories
    """
    by: dict[str, list[float]] = {}
    for r in rows:
        by.setdefault(r["category"], []).append(r[metric])
    return [float(np.mean(v)) for _, v in sorted(by.items())]


def bootstrap(values: list[float], n: int = N_BOOT) -> tuple[float, float, float]:
    """
    95% interval of category means
    """
    v = np.asarray(values)
    rng = np.random.default_rng(0)
    means = [v[rng.choice(len(v), len(v))].mean() for _ in range(n)]
    return (
        float(v.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def fmt(t: tuple[float, float, float], pct: bool = False) -> str:
    return (
        f"{t[0]:.0%} [{t[1]:.0%}, {t[2]:.0%}]"
        if pct
        else f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
    )


def md_table(rows: list[dict]) -> str:
    """
    Built for readability of a .md table
    """
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    return "\n".join(
        lines + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run and report the full experiment.")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument(
        "--force",
        action="store_true",
        help="recompute descriptors and few-shot results",
    )
    ap.add_argument(
        "--report-only", action="store_true", help="only rebuild tables and figures"
    )
    args = ap.parse_args()
    out = Path(args.results_dir)
    desc_path = lambda c, s: out / "descriptors" / f"{c}_seed{s}.npz"  # noqa: E731

    # descriptors and few-shot classification
    if not args.report_only:
        need = [
            c
            for c in args.categories
            if args.force or any(not desc_path(c, s).exists() for s in SEEDS)
        ]
        if need:
            model = load_dinov3()
            for c in need:
                extract_descriptors(model, c, SEEDS, out, args.force)
            del model
        run_few_shot(FEW_SHOT_METHODS, args.categories, out, args.force)

    # can the number of defect types be found with eigengap unsup clustering?
    #
    #
    #
    #
    #
    desc = {}
    for c in args.categories:
        for s in SEEDS:
            d = np.load(desc_path(c, s))
            y = np.unique(d["defect_type"], return_inverse=True)[1]
            if y.max() > 0:  # toothbrush has one defect type
                desc[c, s] = (d["X"], y)
    k_true = {c: int(y.max()) + 1 for (c, _), (_, y) in desc.items()}
    ari = lambda y, lab: round(adjusted_rand_score(y, lab), 4)
    kmeans = lambda X, k, s: KMeans(
        n_clusters=k, n_init=20, random_state=s
    ).fit_predict(X)
    k_rows = []
    for (c, s), (X, y) in desc.items():
        k_hat, labels = eigengap(X, s)
        k_prior = median_low([k for o, k in k_true.items() if o != c])
        k_rows.append(
            dict(
                category=c,
                seed=s,
                k_true=k_true[c],
                eigengap_k=k_hat,
                eigengap_ari=ari(y, labels),
                prior_k=k_prior,
                prior_ari=ari(y, kmeans(X, k_prior, s)),
                true_k_ari=ari(y, kmeans(X, k_true[c], s)),
            )
        )
    k_summary = []
    for label, kk, a in (
        ("eigengap (no labels)", "eigengap_k", "eigengap_ari"),
        ("median k of the other categories", "prior_k", "prior_ari"),
        ("true k given, k-means", "k_true", "true_k_ari"),
    ):
        k_summary.append(
            {
                "how k is chosen": label,
                "exact": f"{np.mean([r[kk] == r['k_true'] for r in k_rows]):.0%}",
                "within ±1": f"{np.mean([abs(r[kk] - r['k_true']) <= 1 for r in k_rows]):.0%}",
                "ARI": f"{np.mean([r[a] for r in k_rows]):.3f}",
            }
        )

    # few-shot tables
    fs = []
    for m in FEW_SHOT_METHODS:
        p = out / "few_shot" / f"{m}.csv"
        if p.exists():
            for r in csv.DictReader(open(p)):
                fs.append(
                    dict(
                        r,
                        shots=int(r["shots"]),
                        draw=int(r["draw"]),
                        accuracy=float(r["accuracy"]),
                        macro_f1=float(r["macro_f1"]),
                        ari=float(r["ari"]),
                    )
                )
    shots = sorted({r["shots"] for r in fs})
    few_shot = []
    for m in FEW_SHOT_METHODS:
        for k in shots:
            rs = [r for r in fs if r["method"] == m and r["shots"] == k]
            if rs:
                few_shot.append(
                    {
                        "method": FEW_SHOT_LABELS[m],
                        "shots per type": k,
                        "draws": len({r["draw"] for r in rs}),
                        "accuracy": fmt(bootstrap(cat_means(rs, "accuracy")), True),
                        "macro F1": fmt(bootstrap(cat_means(rs, "macro_f1"))),
                        "ARI": fmt(bootstrap(cat_means(rs, "ari"))),
                    }
                )
    # differences against A on identical draws.
    key = lambda r: (r["category"], r["shots"], r["draw"])
    base = {key(r): r["accuracy"] for r in fs if r["method"] == "prototype"}
    paired = []
    for m in FEW_SHOT_METHODS[1:]:
        for k in shots:
            rs = [
                dict(r, accuracy=r["accuracy"] - base[key(r)])
                for r in fs
                if r["method"] == m and r["shots"] == k and key(r) in base
            ]
            if rs:
                diffs = cat_means(rs, "accuracy")
                paired.append(
                    {
                        "method": FEW_SHOT_LABELS[m],
                        "shots per type": k,
                        "accuracy minus A (same draws)": fmt(bootstrap(diffs)),
                        "categories where better than A": f"{sum(d > 0 for d in diffs)} of {len(diffs)}",
                    }
                )

    tables = {
        "k_summary": (
            "Can the number of defect types be found without labels?",
            k_summary,
        ),
        "few_shot": ("Few-shot: sorting defect images into known types", few_shot),
        "few_shot_paired": (
            "Few-shot: other methods against A on identical draws",
            paired,
        ),
    }
    write_csv(out / "k_estimates.csv", k_rows)
    md = [
        "# Sorting defect types with frozen DINOv3",
        "",
        f"{len({c for c, _ in desc})} MVTec AD categories with more than one defect type; k estimated "
        f"on {len(SEEDS)} seeds, few-shot on seed 0. 'combined' excluded. 95% intervals from "
        "resampling categories. Generated by `scripts/final_experiment.py`.",
        "",
    ]
    for name, (title, t) in tables.items():
        if t:
            write_csv(out / f"{name}.csv", t)
            md += [f"## {title}", "", md_table(t), ""]

    # figures
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figures = ["anomaly_maps"]

    # Accuracy and ARI against shots per type with eigengap unsupervised clustering as references.
    if fs:
        refs = {
            "no labels given: eigengap k spectral clustering": np.mean(
                [r["eigengap_ari"] for r in k_rows]
            ),
            "true k given: k-means (no labels otherwise)": np.mean(
                [r["true_k_ari"] for r in k_rows]
            ),
        }
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
        for ax, metric, title in zip(
            axes,
            ("accuracy", "ari"),
            ("Accuracy on the remaining defect images", "ARI of the grouping"),
        ):
            ends = []
            # The descriptor ablation and the early-stopped head are in the tables only:
            # early stopping kept the untrained head (= A) in 13 of 14 categories, so B
            # would sit on top of A.
            for j, m in enumerate(
                m for m in FEW_SHOT_METHODS if m not in ("prototype_raw", "head")
            ):
                pts = [
                    (k, *bootstrap(cat_means(rs, metric), n=1000))
                    for k in shots
                    if (rs := [r for r in fs if r["method"] == m and r["shots"] == k])
                ]
                if not pts:
                    continue
                k, v, lo, hi = map(np.array, zip(*pts))
                ax.fill_between(k, lo, hi, color=COLORS[j], alpha=0.12, lw=0)
                ax.plot(
                    k,
                    v,
                    color=COLORS[j],
                    lw=2,
                    marker="o",
                    ms=7,
                    mec="white",
                    mew=1.5,
                    label=FEW_SHOT_LABELS[m],
                )
                ends.append(
                    (
                        v[-1],
                        k[-1],
                        f"{v[-1]:.2f}" if metric == "ari" else f"{v[-1]:.0%}",
                    )
                )
            placed: list[list] = []
            for val, x, text in sorted(ends):
                if placed and placed[-1][2] == text and abs(placed[-1][0] - val) < 0.01:
                    continue
                placed.append(
                    [val, max(val, placed[-1][1] + 0.04) if placed else val, text, x]
                )
            for val, y, text, x in placed:
                ax.annotate(
                    text,
                    (x, val),
                    xytext=(x + 0.12, y),
                    textcoords="data",
                    va="center",
                    fontsize=8,
                    color=INK,
                )
            if metric == "ari":
                for label, val in refs.items():
                    ax.axhline(val, color=INK_2, lw=1, ls="--")
                    ax.text(shots[0], val + 0.012, label, fontsize=7.5, color=INK_2)
            else:
                ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
            ax.set_title(title, fontsize=11, color=INK, loc="left")
            ax.set_xticks(shots)
            ax.set_xlim(shots[0] - 0.3, shots[-1] + 0.8)
            ax.set_ylim(0, 1.02)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=INK_2, labelsize=8)
            ax.set_xlabel("labelled examples per defect type", fontsize=9, color=INK_2)
        axes[0].legend(frameon=False, fontsize=8, loc="lower right")
        fig.suptitle(
            "Sorting defects into known types from a few labelled examples "
            "(95% interval mean over categories)",
            fontsize=12,
            color=INK,
            x=0.01,
            ha="left",
        )
        fig.tight_layout()
        fig.savefig(fig_dir / "few_shot.png", dpi=140, facecolor="white")
        plt.close(fig)
        figures.insert(0, "few_shot")

    # One defect image per category with its above-threshold patches and true outline.
    cols = 5
    n_rows = -(-len(args.categories) // cols)
    fig, axes = plt.subplots(
        n_rows, cols, figsize=(2.6 * cols, 2.8 * n_rows), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, c in zip(axes.flat, args.categories):
        d = np.load(desc_path(c, SEEDS[0]))
        i = len(d["path"]) // 2
        with Image.open(str(d["path"][i])) as im:
            ax.imshow(im.convert("RGB").resize((256, 256)))
        m = np.asarray(
            Image.fromarray(d["score_maps"][i].astype(np.float32)).resize(
                (256, 256), Image.Resampling.BILINEAR
            )
        )
        ax.imshow(np.ma.masked_less(m, float(d["threshold"])), cmap="magma", alpha=0.55)
        if str(d["mask_path"][i]):
            with Image.open(str(d["mask_path"][i])) as mask:
                outline = (
                    np.asarray(
                        mask.convert("L").resize((256, 256), Image.Resampling.NEAREST)
                    )
                    > 0
                )
            ax.contour(outline, levels=[0.5], colors="#00b894", linewidths=1)
        ax.set_title(f"{c}: {d['defect_type'][i]}", fontsize=8, color=INK)
    fig.suptitle(
        "Patches above anomaly threshold (heat) and GT defect outline (green)",
        fontsize=10,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "anomaly_maps.png", dpi=120, facecolor="white")
    plt.close(fig)

    md += ["## Figures", ""] + [f"![{n}](figures/{n}.png)" for n in figures]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
