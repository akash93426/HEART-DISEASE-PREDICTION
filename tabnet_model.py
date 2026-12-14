
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from pytorch_tabnet.tab_model import TabNetClassifier

# 1. Locate the main project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Locate and load the cleaned dataset
data_path = project_folder / "data" / "heart_disease_cleaned.csv"

if not data_path.exists():
    raise FileNotFoundError(
        f"Dataset not found: {data_path}\n"
        "Make sure heart_disease_cleaned.csv is inside the data folder."
    )

df = pd.read_csv(data_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# 3. Separate input features and target
X = df.drop(columns=["HeartDisease"])
y = df["HeartDisease"]

# 4. Convert categorical columns into numerical values
X = pd.get_dummies(X, drop_first=False)

# Convert features and target to the required data types
X = X.astype(np.float32)
y = y.astype(np.int64)

# 5. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Convert data into NumPy arrays for TabNet
X_train = X_train.to_numpy()
X_test = X_test.to_numpy()
y_train = y_train.to_numpy()
y_test = y_test.to_numpy()

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Number of input features:", X_train.shape[1])

# 6. Create the TabNet model
model = TabNetClassifier(
    seed=42,
    verbose=10
)

# 7. Train the model
print("\nTraining TabNet model...")

model.fit(
    X_train=X_train,
    y_train=y_train,
    eval_set=[(X_train, y_train)],
    eval_name=["train"],
    eval_metric=["auc"],
    max_epochs=100,
    patience=15,
    batch_size=256,
    virtual_batch_size=64,
    num_workers=0,
    drop_last=False
)

# 8. Make predictions on the test data
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 9. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)

print("\n===== TABNET MODEL RESULTS =====")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 10. Save the results in the results folder
results_folder = project_folder / "results"
results_folder.mkdir(parents=True, exist_ok=True)

results = pd.DataFrame([{
    "Model": "TabNet",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "ROC_AUC": roc_auc,
    "True_Negatives": int(cm[0, 0]),
    "False_Positives": int(cm[0, 1]),
    "False_Negatives": int(cm[1, 0]),
    "True_Positives": int(cm[1, 1])
}])

results_path = results_folder / "tabnet_results.csv"
results.to_csv(results_path, index=False)

print("\nResults saved to:", results_path)

