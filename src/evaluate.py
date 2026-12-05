
import os
import yaml
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Load pipeline parameters
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

# Configure MLflow
mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
mlflow.set_experiment(params["mlflow"]["experiment_name"])

# Load testing data
test_data = pd.read_csv("data/test.csv")

X_test = test_data.drop(columns=["num"])
y_test = test_data["num"]

# Model files
model_files = {
    "Random Forest": "models/random_forest.pkl",
    "XGBoost": "models/xgboost.pkl"
}

results = []

for name, model_path in model_files.items():

    model = joblib.load(model_path)

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Log experiment in MLflow
    with mlflow.start_run(run_name=name):

        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=model,
            name="heart_disease_model",
            serialization_format="cloudpickle"
        )

    results.append({
        "Model": name,
        **metrics
    })

    print(f"\n{name} Evaluation:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

# Save evaluation results
os.makedirs("reports", exist_ok=True)

results_df = pd.DataFrame(results)
results_df.to_csv("reports/metrics.csv", index=False)

print("\nEvaluation completed successfully!")
print("\nFinal Model Comparison:")
print(results_df.to_string(index=False))
