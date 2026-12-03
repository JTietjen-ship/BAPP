import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import spearmanr
import os
from datetime import datetime
from DMSpredictor import DMSPredictor
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

####################################
####### 0: Experiment Config #######
####################################

RESULTS_CSV = "results/binding_affinity_only/experiment_results.csv"
HISTORY_CSV = "results/binding_affinity_only/epoch_history.csv"

architectures = [[256, 128, 64, 32], [128, 64, 32, 16], [64, 32, 16], [32, 16]]
split_options = ["amino acid change", "random", "position"]

split_type = split_options[1]
hidden_dims = architectures[3]
dropout_rate = 0.2
lr = 1e-3
weight_decay = 1e-2
batch_size = 32
epochs = 150
seed = 42

run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
arch_str = "-".join(map(str, hidden_dims))
config_label = f"{split_type} | arch={arch_str} | lr={lr} | do={dropout_rate}"


###############################
####### 1: Data Imports #######
###############################

data_path = "data/PDApred_combined.csv"
df = pd.read_csv(data_path)

X = df[["pred_BINDINGAFFINITY_kcal_mol"]]
Y = df["DMS_score"]




##############################
####### 2: Data Splits #######
##############################

# Device setup for torch
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Running on device: {device}")

df[["wt_aa", "mut_aa"]] = df["mutant"].str.extract(
    r"^([A-Z])\d+([A-Z])$"
)

AA_TYPES = {
    "polar": set("STNQCY"),
    "nonpolar": set("AVLIMFWGP"),
    "positive": set("KRH"),
    "negative": set("DE")
}

def get_aa_type(aa):
    for aa_type, amino_acids in AA_TYPES.items():
        if aa in amino_acids:
            return aa_type
    return "unknown"

df["wt_type"] = df["wt_aa"].apply(get_aa_type)
df["mut_type"] = df["mut_aa"].apply(get_aa_type)
df["substitution_type"] = (
    df["wt_type"] + "_to_" + df["mut_type"]
)

if split_type == "random":
    # Random Splits
    torch.manual_seed(42)
    indices = torch.randperm(len(X))
    split = int(0.8 * len(X))  # 80% train, 20% validation

    train_idx, val_mask = indices[:split], indices[split:]

    X_np = X.to_numpy(dtype=np.float32)
    Y_np = Y.to_numpy(dtype=np.float32).reshape(-1, 1)

    X_train = torch.tensor(X_np[train_idx])
    y_train = torch.tensor(Y_np[train_idx])

    X_val = torch.tensor(X_np[val_mask])
    y_val = torch.tensor(Y_np[val_mask])

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

elif split_type == "position":
    # Position-based splits
    df["position"] = df["mutant"].str.extract(r"^[A-Z](\d+)[A-Z]$").astype(int)
    torch.manual_seed(42)

    positions = df["position"].unique()
    positions = torch.tensor(positions)
    positions = positions[torch.randperm(len(positions))]

    split = int(0.8 * len(positions))

    train_positions = positions[:split].numpy()
    val_positions = positions[split:].numpy()

    # Create row-level masks
    train_mask = df["position"].isin(train_positions)
    val_mask = df["position"].isin(val_positions)

    X_train = torch.tensor(
        df.loc[train_mask, "pred_BINDINGAFFINITY_kcal_mol"].to_numpy(dtype=np.float32)
    ).unsqueeze(1)
    y_train = torch.tensor(
        df.loc[train_mask, "DMS_score"].to_numpy(dtype=np.float32)
    ).unsqueeze(1)

    X_val = torch.tensor(
        df.loc[val_mask, "pred_BINDINGAFFINITY_kcal_mol"].to_numpy(dtype=np.float32)
    ).unsqueeze(1)
    y_val = torch.tensor(
        df.loc[val_mask, "DMS_score"].to_numpy(dtype=np.float32)
    ).unsqueeze(1)

    # DataLoader
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=32,
        shuffle=True
    )

# amino acid splits in the future
elif split_type == "amino acid change":
    # extract amino acid substitutions
    df[["wt_aa", "mut_aa"]] = df["mutant"].str.extract(
        r"^([A-Z])\d+([A-Z])$"
    )

    AA_TYPES = {
        "polar": set("STNQCY"),
        "nonpolar": set("AVLIMFWGP"),
        "positive": set("KRH"),
        "negative": set("DE")
    }

    def get_aa_type(aa):
        for aa_type, amino_acids in AA_TYPES.items():
            if aa in amino_acids:
                return aa_type
        return "unknown"

    df["wt_type"] = df["wt_aa"].apply(get_aa_type)
    df["mut_type"] = df["mut_aa"].apply(get_aa_type)

    df["substitution_type"] = (
        df["wt_type"] + "_to_" + df["mut_type"]
    )

    # Randomly select substitution categories for validation
    torch.manual_seed(seed)

    substitution_types = df["substitution_type"].unique().tolist()
    permutation = torch.randperm(len(substitution_types))
    substitution_types = [
        substitution_types[i] for i in permutation.tolist()
    ]

    # Split groups greedily to still check generalizability while maintianing 80/20 split
    # achieves 79.91% training ratio on this dataset
    type_counts = df["substitution_type"].value_counts().to_dict()

    target_train = int(0.8 * len(df))

    train_types = []
    val_types = []

    train_count = 0
    val_count = 0

    for sub_type in substitution_types:
        count = type_counts[sub_type]

        if abs((train_count + count) - target_train) < abs(train_count - target_train):
            train_types.append(sub_type)
            train_count += count
        else:
            val_types.append(sub_type)
            val_count += count

    # Create masks
    train_mask = df["substitution_type"].isin(train_types)
    val_mask = df["substitution_type"].isin(val_types)

    # Extract embeddings and scores
    X_train = torch.tensor(
        df.loc[train_mask, "pred_BINDINGAFFINITY_kcal_mol"].to_numpy(dtype=np.float32)
    ).unsqueeze(1)

    y_train = torch.tensor(
        df.loc[train_mask, "DMS_score"].to_numpy(dtype=np.float32)
    ).unsqueeze(1)

    X_val = torch.tensor(
        df.loc[val_mask, "pred_BINDINGAFFINITY_kcal_mol"].to_numpy(dtype=np.float32)
    ).unsqueeze(1)

    y_val = torch.tensor(
        df.loc[val_mask, "DMS_score"].to_numpy(dtype=np.float32)
    ).unsqueeze(1)

    # DataLoader
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True
    )

    
print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Training ratio: {len(X_train) / (len(X_train) + len(X_val)):.2%}")
print()


##############################
####### 3: Define MLP #######
##############################

regressor = DMSPredictor(
    input_dim=X.shape[1], 
    hidden_dims=hidden_dims, 
    dropout=dropout_rate
).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(regressor.parameters(), lr=lr, weight_decay=weight_decay)


################################
####### 4: Training/Eval #######
################################

print(f"\nTraining DMS regressor | Split: {split_type} | Arch: {hidden_dims}...")

best_val_mse = float("inf")
best_val_spearman = -1.0
best_epoch = 0
epoch_records = []

for epoch in range(1, epochs + 1):
    regressor.train()
    train_loss = 0.0

    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        optimizer.zero_grad()
        preds = regressor(batch_X)
        loss = criterion(preds, batch_y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * len(batch_X)

    train_loss /= len(X_train)

    # Evaluate every 5 epochs
    if epoch % 5 == 0 or epoch == 1:
        regressor.eval()
        with torch.no_grad():
            val_preds = regressor(X_val.to(device)).cpu().numpy().flatten()
            val_targets = y_val.numpy().flatten()
            val_mse = np.mean((val_preds - val_targets) ** 2)
            rho, _ = spearmanr(val_targets, val_preds)
            rho = float(rho)

        if rho > best_val_spearman:
                    best_val_spearman = rho
                    best_val_mse = val_mse
                    best_epoch = epoch

        epoch_records.append({
            "run_id": run_id,
            "config_label": config_label,
            "split_type": split_type,
            "architecture": arch_str,
            "lr": lr,
            "dropout": dropout_rate,
            "weight_decay": weight_decay,
            "epoch": epoch,
            "train_mse": round(train_loss, 4),
            "val_mse": round(val_mse, 4),
            "val_spearman": round(rho, 4),
        })

        print(f"Epoch {epoch:02d}/{epochs} | Train MSE: {train_loss:.4f} | Val MSE: {val_mse:.4f} | Val Spearman: {rho:.4f}")


################################
####### 5: Save Results ########
################################

# 1. Save summary row
run_record = pd.DataFrame([{
    "run_id": run_id,
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "dataset": os.path.basename(data_path),
    "split_type": split_type,
    "depth": len(hidden_dims),
    "architecture": arch_str,
    "dropout": dropout_rate,
    "lr": lr,
    "weight_decay": weight_decay,
    "epochs": epochs,
    "best_epoch": best_epoch,
    "best_val_spearman": round(best_val_spearman, 4),
    "best_val_mse": round(best_val_mse, 4),
    "final_train_mse": round(train_loss, 4),
    "final_val_spearman": round(rho, 4),
    "final_val_mse": round(val_mse, 4),
}])

# 2. Save per-epoch learning curves
history_df = pd.DataFrame(epoch_records)
history_df.to_csv(HISTORY_CSV, mode="a", header=not os.path.exists(HISTORY_CSV), index=False)

print(f"\nSaved summary to {RESULTS_CSV} and epoch history to {HISTORY_CSV}")

###################################
####### 6: Rank AA Changes ########
###################################

# Rank AA change types by how well BA predicts them
group_col = "substitution_type"

results = df.loc[val_mask, [group_col]].copy()
results["actual"] = val_targets.flatten()
results["predicted"] = val_preds.flatten()

group_results = []

for group, group_df in results.groupby(group_col):
    if len(group_df) > 1:
        rho, p_value = spearmanr(group_df["actual"], group_df["predicted"])
    else:
        rho, p_value = np.nan, np.nan

    mse = mean_squared_error(group_df["actual"], group_df["predicted"])

    group_results.append({
        "group": group,
        "n": len(group_df),
        "spearman": rho,
        "mse": mse,
        "p_value": p_value,
    })

group_results = pd.DataFrame(group_results).sort_values("spearman", ascending=False)
print(group_results.to_string(index=False))

# Visualize
group_results.plot(
    x="group",
    y="spearman",
    kind="bar",
    legend=False
)

plt.ylabel("Spearman Correlation")
plt.xlabel("Replacement Amino Acid Class")
plt.title("BA-Only Predictive Performance by Amino Acid Class")
plt.axhline(0, linestyle="--", color="black")
plt.tight_layout()
plot_path = f"results/binding_affinity_only/aa_ranking_.png"
plt.savefig(plot_path, dpi=300, bbox_inches="tight")
print(f"Saved plot to {plot_path}")
plt.show()