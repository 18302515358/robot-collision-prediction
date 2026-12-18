# -*- coding: utf-8 -*-
"""Stage 2: descriptive EDA for the Custom6Axis collision dataset.

Run from PyCharm, or: python 02_eda_visualization.py
Outputs: results/eda/ (PNG at 300 dpi, CSV statistics, and text summary).
No training, feature selection, resampling, or modification of source CSVs.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without opening blocking windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "results" / "eda"
CLASS_FILE = BASE / "processed" / "robot_collision_classification.csv"
RAW_FILE = BASE / "robot_collision_15000.csv"

JOINTS = [f"q{i}" for i in range(1, 7)]
FEATURES = JOINTS + ["ee_x", "ee_y", "ee_z"] + [
    f"j{i}_{axis}" for i in (2, 3, 4) for axis in "xyz"
]
LABELS = {0: "Non-collision", 1: "Collision"}
SEED = 42

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.titlesize": 15,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.facecolor": "white",
})


def save(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path.relative_to(BASE)}")


def load_data():
    for path in (CLASS_FILE, RAW_FILE):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing: {path}\nRun 01_data_preprocessing.py first "
                "and keep the original CSV in the project root."
            )
    df = pd.read_csv(CLASS_FILE)
    raw = pd.read_csv(RAW_FILE)
    if (df.shape != (15000, 19) or raw.shape != (15000, 29)
            or set(df.columns) != set(FEATURES + ["collision"])
            or not set(FEATURES + ["collision", "min_distance"]).issubset(raw.columns)):
        raise ValueError("Unexpected dataset shape or columns. Check Stage 1.")
    if not np.isfinite(df.to_numpy(dtype=float)).all() or not np.isfinite(
            raw.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite data found.")
    if set(df["collision"].unique()) != {0, 1} or df.duplicated().any():
        raise ValueError("Invalid collision labels or duplicate rows.")
    if not np.allclose(df[FEATURES + ["collision"]].to_numpy(),
                       raw[FEATURES + ["collision"]].to_numpy(),
                       rtol=1e-9, atol=1e-12):
        raise ValueError("Raw and processed rows do not match. Re-run Stage 1.")
    return df, raw


def class_distribution(df):
    counts = df["collision"].value_counts().reindex([0, 1])
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    bars = ax.bar([LABELS[i] for i in counts.index], counts, width=0.55)
    ax.bar_label(bars, labels=[f"{n:,} ({n/len(df):.1%})" for n in counts],
                 padding=5)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Number of samples")
    ax.set_title("Collision class distribution")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    save(fig, "01_class_distribution")


def joint_distributions(df):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), layout="constrained")
    for ax, col in zip(axes.flat, JOINTS):
        bins = np.histogram_bin_edges(df[col], bins=35)
        for k, label in LABELS.items():
            ax.hist(df.loc[df.collision == k, col], bins=bins, density=True,
                    histtype="step", linewidth=1.5, label=label)
        ax.set_title(col)
        ax.set_xlabel("Joint angle (rad)")
        ax.set_ylabel("Probability density")
        ax.grid(alpha=.15)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Joint-angle distributions by collision class")
    save(fig, "02_joint_angle_distributions")


def correlation(df):
    corr = df[FEATURES].corr(method="pearson")
    corr.to_csv(OUT / "feature_correlation.csv", float_format="%.8f")
    fig, ax = plt.subplots(figsize=(10, 8.8), layout="constrained")
    im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r",
                   interpolation="nearest")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right")
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            r = corr.iloc[i, j]
            ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=6.2,
                    color="white" if abs(r) > .65 else "black")
    fig.colorbar(im, ax=ax, shrink=.82, label="Pearson correlation")
    ax.set_title("Input-feature correlation matrix (18 features)")
    save(fig, "03_feature_correlation")


def workspace(df):
    # Reproducible display sample; retain each class's approximate proportion.
    samples = [
        df.loc[df.collision == k].sample(frac=.25, random_state=SEED)
        for k in LABELS
    ]
    fig = plt.figure(figsize=(8, 6.5), layout="constrained")
    ax = fig.add_subplot(111, projection="3d")
    for k, sub in zip(LABELS, samples):
        ax.scatter(sub.ee_x, sub.ee_y, sub.ee_z, s=5, alpha=.35,
                   label=f"{LABELS[k]} (n={len(sub):,})", depthshade=False)
    ax.set_xlabel("End-effector X")
    ax.set_ylabel("End-effector Y")
    ax.set_zlabel("End-effector Z")
    spans = df[["ee_x", "ee_y", "ee_z"]].max() - df[["ee_x", "ee_y", "ee_z"]].min()
    ax.set_box_aspect(np.maximum(spans.to_numpy(), 1e-9))
    ax.view_init(elev=24, azim=45)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("End-effector workspace (25% sample per class)")
    save(fig, "04_end_effector_workspace")


def joint_boxplots(df):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.3), layout="constrained")
    for ax, col in zip(axes.flat, JOINTS):
        ax.boxplot([df.loc[df.collision == k, col] for k in LABELS],
                   showfliers=False, widths=.55)
        ax.set_xticks([1, 2], ["Non-collision", "Collision"])
        ax.tick_params(axis="x", labelsize=8)
        ax.set_title(col)
        ax.set_ylabel("Joint angle (rad)")
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Joint-angle comparison by collision class")
    save(fig, "05_joint_angle_boxplots")


def projections(df):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), layout="constrained")
    for ax, (x, y) in zip(axes, [("ee_x", "ee_y"), ("ee_x", "ee_z"), ("ee_y", "ee_z")]):
        for k, label in LABELS.items():
            sub = df.loc[df.collision == k].sample(frac=.25, random_state=SEED)
            ax.scatter(sub[x], sub[y], s=5, alpha=.28, label=label)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=.15)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("End-effector workspace projections (25% sample per class)")
    save(fig, "06_workspace_projections")


def clearance(raw):
    # min_distance is a diagnostic / regression target, NEVER a classifier input.
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    bins = np.histogram_bin_edges(raw["min_distance"], bins=45)
    for k, label in LABELS.items():
        vals = raw.loc[raw.collision == k, "min_distance"]
        ax.hist(vals, bins=bins, histtype="step", linewidth=1.8,
                label=label)
    ax.set_xlabel("Minimum clearance (dataset units)")
    ax.set_ylabel("Number of samples")
    ax.set_title("Minimum-clearance distribution (target audit only)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    save(fig, "07_minimum_clearance_audit")


def write_statistics(df, raw):
    counts = df.collision.value_counts().reindex([0, 1])
    pd.DataFrame({
        "collision": [0, 1],
        "class": [LABELS[k] for k in LABELS],
        "count": counts.to_numpy(),
        "percentage": counts.to_numpy() / len(df) * 100,
    }).to_csv(OUT / "class_statistics.csv", index=False, float_format="%.6f")
    df[FEATURES].describe().T.to_csv(OUT / "feature_statistics.csv",
                                    float_format="%.8f")
    df.groupby("collision")[FEATURES].agg(["mean", "std", "median", "min", "max"]).to_csv(
        OUT / "feature_statistics_by_class.csv", float_format="%.8f")
    audit = raw.groupby("collision")["min_distance"].agg(["count", "min", "max", "mean", "median"])
    audit.to_csv(OUT / "minimum_clearance_statistics.csv", float_format="%.10f")
    zero = raw["min_distance"].eq(0)
    match = int((zero.astype(int) == raw.collision).sum())
    report = (
        "Custom6Axis - Stage 2: Exploratory Data Analysis\n"
        "================================================\n"
        f"Original dataset shape: {raw.shape}\n"
        f"Classification dataset shape: {df.shape}\n"
        f"Input features: {len(FEATURES)}\n"
        f"Missing values (classification): {df.isna().sum().sum()}\n"
        f"Duplicate rows (classification): {df.duplicated().sum()}\n"
        f"Non-collision: {counts[0]} ({counts[0]/len(df):.2%})\n"
        f"Collision: {counts[1]} ({counts[1]/len(df):.2%})\n"
        f"Majority-class baseline accuracy: {counts.max()/len(df):.2%}\n"
        f"Agreement of zero-clearance rule with collision label: {match}/{len(raw)}\n"
        "\nMinimum clearance by class:\n" + audit.to_string() +
        "\n\nNotes:\n"
        "- min_distance is excluded from all classifier inputs and feature correlations.\n"
        "- Clearance audit is descriptive and does not represent model performance.\n"
        "- Workspace plots use a fixed 25% sample per class (seed=42).\n"
        "- Other statistics use all 15,000 samples.\n"
        "- Spatial labels omit physical units pending MATLAB metadata verification.\n"
        "- Full-dataset EDA is descriptive only; use training data for later fitted transforms,\n"
        "  feature selection and model development; reserve the test set for final evaluation.\n"
        "- No source data were modified, standardized or resampled.\n"
    )
    (OUT / "eda_summary.txt").write_text(report, encoding="utf-8")
    print("\n" + report)


def main():
    print("=" * 54)
    print("Custom6Axis - Stage 2: Exploratory Data Analysis")
    print("=" * 54)
    df, raw = load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Classification shape: {df.shape}")
    print(f"Input features: {len(FEATURES)}")
    class_distribution(df)
    joint_distributions(df)
    correlation(df)
    workspace(df)
    joint_boxplots(df)
    projections(df)
    clearance(raw)
    write_statistics(df, raw)
    print("\nEDA completed successfully.")
    print(f"Output directory: {OUT}")


if __name__ == "__main__":
    main()
