
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from interpret.glassbox import ExplainableBoostingClassifier

# 1. Locate the main project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load the cleaned dataset
data_path = project_folder / "data" / "heart_disease_cleaned.csv"

if not data_path.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {data_path}\n"
        "Check that heart_disease_cleaned.csv is inside the data folder."
    )

data = pd.read_csv(data_path)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# 3. Separate features and target
X = data.drop("HeartDisease", axis=1)
y = data["HeartDisease"]

# 4. Convert categorical columns into numeric columns
X = pd.get_dummies(X, drop_first=True)

# 5. Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# 6. Create and train the EBM model
model = ExplainableBoostingClassifier(random_state=42)
model.fit(X_train, y_train)

print("\nEBM model trained successfully!")

# 7. Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 8. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)

print("\n========== EBM MODEL RESULTS ==========")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print("\nConfusion Matrix:")
print(cm)

# 9. Save evaluation results
results_folder = project_folder / "results"
results_folder.mkdir(parents=True, exist_ok=True)

results = pd.DataFrame([{
    "Model": "Explainable Boosting Machine (EBM)",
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

results_path = results_folder / "ebm_results.csv"
results.to_csv(results_path, index=False)

print("\nResults saved to:", results_path)

# 10. Save the trained EBM model
models_folder = project_folder / "models"
models_folder.mkdir(parents=True, exist_ok=True)

model_path = models_folder / "ebm_model.joblib"
joblib.dump(model, model_path)

print("\nTrained EBM model saved successfully!")
print("Model location:", model_path)

# 11. Save the feature names used during training
feature_names_path = models_folder / "ebm_feature_names.joblib"
joblib.dump(list(X_train.columns), feature_names_path)

print("Feature names saved to:", feature_names_path)

