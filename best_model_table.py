import argparse
import glob

import matplotlib.pyplot as plt
import pandas as pd

# label -> path or glob pattern to results CSV(s) with the columns shown in your example
INPUT_TYPES = {
    "BA + embeddings": "results/combined_inputs/experiment_results.csv",
    "Embeddings only": "results/embeddings_only/experiment_results.csv",
    "BA only": "results/binding_affinity_only/experiment_results.csv",
}

SELECT_BY = "best_val_mse"  # lower is better

# (column in CSV, header in table, format string)
DISPLAY_COLS = [
    # ("run_id", "Run ID", "{}"),
    ("split_type", "Split", "{}"),
    ("architecture", "Architecture", "{}"),
    # ("depth", "Depth", "{:.0f}"),
    # ("dropout", "Dropout", "{:g}"),
    # ("lr", "LR", "{:g}"),
    # ("weight_decay", "Weight decay", "{:g}"),
    ("best_epoch", "Best epoch", "{:.0f}"),
    ("best_val_mse", "Best val MSE", "{:.4f}"),
    ("best_val_spearman", "Best val Spearman", "{:.4f}"),
    # ("final_train_mse", "Final train MSE", "{:.4f}"),
]


def load_best(label: str, pattern: str) -> pd.Series:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched {pattern!r} for '{label}'")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.dropna(subset=[SELECT_BY])
    best = df.loc[df[SELECT_BY].idxmin()].copy()
    best["input_type"] = label
    # best["n_runs"] = len(df)
    return best


def build_table() -> pd.DataFrame:
    rows = [load_best(label, pattern) for label, pattern in INPUT_TYPES.items()]
    return pd.DataFrame(rows).reset_index(drop=True)


def render(table: pd.DataFrame, out_prefix: str) -> None:
    cols = [c for c, _, _ in DISPLAY_COLS if c in table.columns]
    headers = ["Input type"] + [h for c, h, _ in DISPLAY_COLS if c in table.columns] #+ ["# runs"]

    cell_text = []
    for _, r in table.iterrows():
        row = [r["input_type"]]
        for c, _, fmt in DISPLAY_COLS:
            if c in table.columns:
                row.append(fmt.format(r[c]))
        # row.append(str(int(r["n_runs"])))
        cell_text.append(row)

    fig, ax = plt.subplots(figsize=(2 + 1.35 * len(headers), 1.2 + 0.6 * len(cell_text)))
    ax.axis("off")
    tbl = ax.table(cellText=cell_text, colLabels=headers, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.8)
    tbl.auto_set_column_width(list(range(len(headers))))

    # style header, and highlight the best MSE overall
    mse_col = headers.index("Best val MSE")
    best_row = table[SELECT_BY].astype(float).idxmin()
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2d3e50")
            cell.set_text_props(color="white", weight="bold")
        elif r - 1 == best_row and c == mse_col:
            cell.set_facecolor("#cfe8cf")
            cell.set_text_props(weight="bold")

    ax.set_title("Best model per input type (selected by lowest validation MSE)", pad=12)
    fig.tight_layout()
    fig.savefig(f"{out_prefix}.png", dpi=200, bbox_inches="tight")
    table.to_csv(f"{out_prefix}.csv", index=False)
    print(f"Saved {out_prefix}.png and {out_prefix}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="best_models_table", help="output file prefix")
    args = ap.parse_args()

    table = build_table()
    print(table[["input_type", "run_id", SELECT_BY, "best_val_spearman"]].to_string(index=False))
    render(table, args.out)