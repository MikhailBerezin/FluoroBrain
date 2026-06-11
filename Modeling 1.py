import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, r2_score
import matplotlib.pyplot as plt

np.random.seed(42)

# -----------------------------
# 1. Generate mock fluorophore dataset
# -----------------------------

n = 200

classes = ["oxonol", "cyanine", "aza-BODIPY", "rhodamine", "squaraine", "coumarin"]

df = pd.DataFrame({
    "Dye_ID": [f"Dye_{i:03d}" for i in range(1, n + 1)],
    "Class": np.random.choice(classes, n),
    "Charge": np.random.choice([-1, 0, 1], n, p=[0.30, 0.40, 0.30]),
    "MW": np.random.normal(620, 90, n).clip(350, 900),
    "tPSA": np.random.normal(45, 18, n).clip(5, 120),
    "logP": np.random.normal(3.2, 1.2, n).clip(-1, 7),
    "logD7_4": np.random.normal(2.8, 1.1, n).clip(-1, 6),
    "pKa": np.random.normal(7.2, 1.2, n).clip(3, 11),
    "Solubility_uM": np.random.lognormal(mean=3.2, sigma=0.8, size=n).clip(1, 300),
    "Quantum_Yield": np.random.beta(2, 8, n).clip(0.01, 0.8),
    "Brightness": np.random.normal(55, 20, n).clip(5, 150),
    "Plasma_Stability_pct": np.random.normal(82, 12, n).clip(30, 100),
})

# -----------------------------
# 2. Create mock biological endpoints
# -----------------------------
# These relationships are synthetic and only for demonstration.
# Higher Papp favored by moderate logD, lower tPSA, lower efflux, good stability.

noise = np.random.normal(0, 4, n)

df["Papp_x10_6_cm_s"] = (
    24
    - 0.025 * (df["MW"] - 500)
    - 0.18 * df["tPSA"]
    + 4.0 * df["logD7_4"]
    - 3.0 * np.abs(df["Charge"])
    + 0.03 * df["Solubility_uM"]
    + noise
).clip(0.1, 70)

df["Efflux_Ratio"] = (
    1.2
    + 0.04 * df["tPSA"]
    + 0.5 * (df["Charge"] == 1).astype(int)
    + 0.3 * (df["Class"] == "cyanine").astype(int)
    + np.random.normal(0, 0.5, n)
).clip(0.5, 8)

df["Brain_Blood_Ratio"] = (
    0.15 * df["Papp_x10_6_cm_s"]
    - 0.45 * df["Efflux_Ratio"]
    + 0.02 * df["Brightness"]
    + 0.01 * df["Plasma_Stability_pct"]
    + np.random.normal(0, 0.6, n)
).clip(0, 8)

# Define BBB label
df["BBB_Label"] = np.where(
    (df["Papp_x10_6_cm_s"] > 10) &
    (df["Efflux_Ratio"] < 2.5) &
    (df["Brain_Blood_Ratio"] > 1.5),
    "High",
    "Low"
)

# Save mock table
df.to_csv("mock_fluorophore_BBB_dataset.csv", index=False)

print(df.head(10))

# -----------------------------
# 3. Prepare data for modeling
# -----------------------------

features = [
    "Charge", "MW", "tPSA", "logP", "logD7_4", "pKa",
    "Solubility_uM", "Quantum_Yield", "Brightness",
    "Plasma_Stability_pct"
]

X = df[features]
y_class = df["BBB_Label"].map({"Low": 0, "High": 1})
y_reg = df["Brain_Blood_Ratio"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_class, test_size=0.25, random_state=42, stratify=y_class
)

# -----------------------------
# 4. Classification model
# -----------------------------

clf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["Low", "High"]))

cv_scores = cross_val_score(clf, X, y_class, cv=5, scoring="roc_auc")
print("Cross-validated ROC-AUC:", cv_scores.mean().round(3), "+/-", cv_scores.std().round(3))

# -----------------------------
# 5. Regression model for brain uptake
# -----------------------------

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y_reg, test_size=0.25, random_state=42
)

reg = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

reg.fit(X_train_r, y_train_r)
y_pred_r = reg.predict(X_test_r)

r2 = r2_score(y_test_r, y_pred_r)
print("\nBrain:blood ratio regression R2:")
print(f"{r2:.3f}")

# -----------------------------
# 6. Feature importance plot
# -----------------------------

importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=True)

plt.figure(figsize=(7, 5))
plt.barh(importances.index, importances.values)
plt.xlabel("Feature importance")
plt.title("Mock BBB Fluorophore Model: Feature Importance")
plt.tight_layout()
plt.savefig("mock_feature_importance.png", dpi=300)
plt.show()

# -----------------------------
# 7. Predicted vs observed plot
# -----------------------------

plt.figure(figsize=(5, 5))
plt.scatter(y_test_r, y_pred_r)
plt.xlabel("Observed brain:blood ratio")
plt.ylabel("Predicted brain:blood ratio")
plt.title("Mock Predicted vs Observed Brain Uptake")
plt.tight_layout()
plt.savefig("mock_predicted_vs_observed.png", dpi=300)
plt.show()

# -----------------------------
# 8. Candidate ranking
# -----------------------------

df["Predicted_BBB_Probability"] = clf.predict_proba(X)[:, 1]
df["Predicted_Brain_Blood_Ratio"] = reg.predict(X)

ranked = df.sort_values(
    by=["Predicted_BBB_Probability", "Predicted_Brain_Blood_Ratio"],
    ascending=False
)

top_candidates = ranked[
    [
        "Dye_ID", "Class", "Charge", "MW", "tPSA", "logD7_4",
        "Papp_x10_6_cm_s", "Efflux_Ratio", "Brain_Blood_Ratio",
        "Predicted_BBB_Probability", "Predicted_Brain_Blood_Ratio"
    ]
].head(10)

top_candidates.to_csv("top_mock_BBB_candidates.csv", index=False)

print("\nTop predicted BBB-permeable fluorophores:")
print(top_candidates)