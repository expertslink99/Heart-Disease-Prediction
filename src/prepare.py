
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

# Load pipeline parameters
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

# Load original dataset
data = pd.read_csv("data/Heart_Disease_Prediction.csv")

# Remove ID and duplicate records
data.drop(columns=["id"], errors="ignore", inplace=True)
data.drop_duplicates(inplace=True)

# Convert target into binary classification
data["num"] = (data["num"] > 0).astype(int)

# Separate features and target
X = data.drop(columns=["num"])
y = data["num"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params["prepare"]["test_size"],
    random_state=params["prepare"]["random_state"],
    stratify=y
)

# Save training and testing datasets
train_data = X_train.copy()
train_data["num"] = y_train

test_data = X_test.copy()
test_data["num"] = y_test

train_data.to_csv("data/train.csv", index=False)
test_data.to_csv("data/test.csv", index=False)

print("Data preparation completed!")
print("Training records:", len(train_data))
print("Testing records:", len(test_data))
