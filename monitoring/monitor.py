
import os
import json
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp, chi2_contingency

# ==========================================
# 1. LOAD DATA
# ==========================================

reference_data = pd.read_csv("data/train.csv")
current_data = pd.read_csv("data/test.csv")

print("Reference data shape:", reference_data.shape)
print("Current data shape:", current_data.shape)


# ==========================================
# 2. SEPARATE FEATURES AND TARGET
# ==========================================

target_column = "num"

reference_features = reference_data.drop(columns=[target_column])
current_features = current_data.drop(columns=[target_column])

common_columns = [
    col for col in reference_features.columns
    if col in current_features.columns
]

numeric_columns = reference_features[common_columns].select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = [
    col for col in common_columns
    if col not in numeric_columns
]


# ==========================================
# 3. NUMERICAL FEATURE DRIFT
# ==========================================

drift_results = []

for column in numeric_columns:

    ref = reference_features[column].dropna()
    cur = current_features[column].dropna()

    if len(ref) == 0 or len(cur) == 0:
        continue

    statistic, p_value = ks_2samp(ref, cur)

    drift_results.append({
        "Feature": column,
        "Feature_Type": "Numerical",
        "Test": "KS Test",
        "Statistic": float(statistic),
        "P_Value": float(p_value),
        "Drift_Detected": bool(p_value < 0.05)
    })


# ==========================================
# 4. CATEGORICAL FEATURE DRIFT
# ==========================================

for column in categorical_columns:

    ref = reference_features[column].fillna(
        "Missing"
    ).astype(str)

    cur = current_features[column].fillna(
        "Missing"
    ).astype(str)

    categories = sorted(set(ref.unique()) | set(cur.unique()))

    ref_counts = ref.value_counts().reindex(
        categories, fill_value=0
    )

    cur_counts = cur.value_counts().reindex(
        categories, fill_value=0
    )

    contingency_table = np.array([
        ref_counts.values,
        cur_counts.values
    ])

    if contingency_table.shape[1] < 2:
        continue

    statistic, p_value, _, _ = chi2_contingency(
        contingency_table
    )

    drift_results.append({
        "Feature": column,
        "Feature_Type": "Categorical",
        "Test": "Chi-Square Test",
        "Statistic": float(statistic),
        "P_Value": float(p_value),
        "Drift_Detected": bool(p_value < 0.05)
    })


# ==========================================
# 5. SAVE DRIFT REPORT
# ==========================================

os.makedirs("reports", exist_ok=True)

drift_report = pd.DataFrame(drift_results)

drift_report.to_csv(
    "reports/data_drift_report.csv",
    index=False
)

print("\nDATA DRIFT RESULTS")

if not drift_report.empty:
    print(drift_report.to_string(index=False))

total_features = len(drift_report)

drifted_features = (
    int(drift_report["Drift_Detected"].sum())
    if total_features > 0 else 0
)

monitoring_summary = {
    "reference_dataset": "data/train.csv",
    "current_dataset": "data/test.csv",
    "total_features_tested": total_features,
    "features_with_drift": drifted_features,
    "drift_threshold": 0.05,
    "monitoring_status": (
        "Drift detected"
        if drifted_features > 0
        else "No drift detected"
    )
}

with open("reports/monitoring_report.json", "w") as file:
    json.dump(monitoring_summary, file, indent=4)

print("\nMONITORING SUMMARY")
print(json.dumps(monitoring_summary, indent=4))
