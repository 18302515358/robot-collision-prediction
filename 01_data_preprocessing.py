from pathlib import Path

import pandas as pd
import numpy as np

# 1. File paths
BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "processed"
OUTPUT.mkdir(exist_ok=True)

# 2. Load the original dataset
df = pd.read_csv(BASE / "robot_collision_15000.csv")

print("=" * 50)
print("Original Dataset")
print("=" * 50)

print("Dataset shape:", df.shape)
print("Missing values:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

# 3. Validate data
assert df.shape == (15000, 29)
assert np.isfinite(df.to_numpy()).all()
assert df.duplicated().sum() == 0
assert set(df["collision"].unique()) == {0, 1}

# 4. Check constant and duplicate features
constant_cols = ["j1_x", "j1_y", "j1_z"]

duplicate_pairs = [
    ("j5_x", "j4_x"),
    ("j5_y", "j4_y"),
    ("j5_z", "j4_z"),
    ("j6_x", "ee_x"),
    ("j6_y", "ee_y"),
    ("j6_z", "ee_z")
]

for col in constant_cols:
    assert df[col].nunique() == 1

for col1, col2 in duplicate_pairs:
    assert df[col1].equals(df[col2])

# 5. Remove unnecessary features
drop_cols = constant_cols + [
    pair[0] for pair in duplicate_pairs
]

df_clean = df.drop(columns=drop_cols)

# 6. Prevent target leakage
X = df_clean.drop(
    columns=["collision", "min_distance"]
)

y = df_clean["collision"].astype(int)

assert X.shape == (15000, 18)

# 7. Create classification dataset
classification = X.copy()
classification["collision"] = y

# 8. Create optional regression dataset
regression = X.copy()
regression["min_distance"] = df["min_distance"]

# 9. Save processed datasets
classification.to_csv(
    OUTPUT / "robot_collision_classification.csv",
    index=False
)

regression.to_csv(
    OUTPUT / "robot_collision_regression.csv",
    index=False
)

# 10. Display results
print("\n" + "=" * 50)
print("Preprocessing Results")
print("=" * 50)

print("Removed features:", drop_cols)
print("Number of input features:", X.shape[1])
print("Classification shape:", classification.shape)
print("Regression shape:", regression.shape)

print("\nClass distribution:")
print(y.value_counts().sort_index())

print("\nRemaining input features:")
print(X.columns.tolist())

print("\nData preprocessing completed.")
