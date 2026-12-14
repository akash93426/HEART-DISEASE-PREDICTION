
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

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

# 3. Separate features and target
X = df.drop(columns=["HeartDisease"])
y = df["HeartDisease"]

# 4. Convert categorical features into numerical columns
X = pd.get_dummies(X, drop_first=False)

# 5. Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 6. Standardize the features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nTraining rows:", len(X_train_scaled))
print("Testing rows:", len(X_test_scaled))
print("Number of input features:", X_train_scaled.shape[1])

# 7. Create the QDA model
model = QuadraticDiscriminantAnalysis(reg_param=0.1)

# 8. Train the model
print("\nTraining QDA model...")
model.fit(X_train_scaled, y_train)

print("QDA model trained successfully!")

# 9. Make predictions
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# 10. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)

print("\n===== QDA MODEL RESULTS =====")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 11. Save results inside the results folder
results_folder = project_folder / "results"
results_folder.mkdir(parents=True, exist_ok=True)

results = pd.DataFrame([{
    "Model": "Quadratic Discriminant Analysis (QDA)",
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

results_path = results_folder / "qda_results.csv"
results.to_csv(results_path, index=False)

print("\nResults saved to:", results_path)



