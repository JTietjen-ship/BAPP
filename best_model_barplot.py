import argparse
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# label -> path or glob pattern to results CSV(s)
INPUT_TYPES = {
    "BA + embeddings": "results/combined_inputs/experiment_results.csv",
    "Embeddings only": "results/embeddings_only/experiment_results.csv",
    # "BA only": "results/binding_affinity_only/experiment_results.csv",
}
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]

SPLIT_ORDER = ["random", "position", "amino acid change"]  # x-axis order; others appended
METRIC = "best_val_mse"  # lower is better


def load_all() -> pd.DataFrame:
    frames = []
    for label, pattern in INPUT_TYPES.items():
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No files matched {pattern!r} for '{label}'")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df["input_type"] = label
        frames.append(df)
    return pd.concat(frames, ignore_index=True).dropna(subset=[METRIC])


def best_per_group(df: pd.DataFrame) -> pd.DataFrame:
    """Row with the lowest best_val_mse for each (input_type, split_type)."""
    idx = df.groupby(["input_type", "split_type"])[METRIC].idxmin()
    return df.loc[idx].reset_index(drop=True)


def footnote(best: pd.DataFrame) -> str:
    parts = []
    for col, name, fmt in [("architecture", "Architecture", "{}"),
                           ("lr", "lr", "{:g}"),
                           ("dropout", "dropout", "{:g}"),
                           ("weight_decay", "weight decay", "{:g}")]:
        if col in best.columns and best[col].nunique() == 1:
            parts.append(f"{name} {fmt.format(best[col].iloc[0])}")
    text = ", ".join(parts)
    if "epochs" in best.columns and best["epochs"].nunique() == 1:
        text += f". Lowest validation MSE over {int(best['epochs'].iloc[0])} epochs."
    else:
        text += ". Lowest validation MSE across runs."
    return text if parts else "Lowest validation MSE across runs."


def plot(best: pd.DataFrame, out_prefix: str) -> None:
    splits = [s for s in SPLIT_ORDER if s in set(best["split_type"])]
    splits += sorted(set(best["split_type"]) - set(splits))
    labels = list(INPUT_TYPES)

    x = np.arange(len(splits))
    width = 0.8 / len(labels)

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, label in enumerate(labels):
        sub = best[best["input_type"] == label].set_index("split_type")
        vals = [sub.loc[s, METRIC] if s in sub.index else np.nan for s in splits]
        offset = (i - (len(labels) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=COLORS[i % len(COLORS)])
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in splits], fontsize=11)
    ax.set_ylabel("Lowest validation MSE (lower is better)")
    ax.set_ylim(0, best[METRIC].max() * 1.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncol=len(labels), fontsize=9)

    fig.text(0.5, 0.01, footnote(best), ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{out_prefix}.png", dpi=200, bbox_inches="tight")

    cols = ["input_type", "split_type", "run_id", "architecture", "depth", "dropout", "lr",
            "weight_decay", "best_epoch", "best_val_mse", "best_val_spearman"]
    best[[c for c in cols if c in best.columns]].to_csv(f"{out_prefix}.csv", index=False)
    print(f"Saved {out_prefix}.png and {out_prefix}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="best_val_mse_barplot")
    args = ap.parse_args()

    best = best_per_group(load_all())
    print(best[["input_type", "split_type", "run_id", METRIC]].to_string(index=False))
    plot(best, args.out)