# ============================================================
# CARDIOCARE AI
# MODEL ACCURACY COMPARISON
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from pytorch_tabnet.tab_model import TabNetClassifier


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\nCARDIOCARE AI - MODEL ACCURACY COMPARISON")
print("=" * 60)

data = pd.read_csv("data/heart_disease_cleaned.csv")

print("\nDataset Loaded Successfully")
print("Dataset Shape:", data.shape)


# ============================================================
# 2. SEPARATE FEATURES AND TARGET
# ============================================================

X = data.drop("HeartDisease", axis=1)
y = data["HeartDisease"]

print("\nInput Features:", X.shape[1])
print("Target Variable: HeartDisease")


# ============================================================
# 3. DATA PREPROCESSING
# ============================================================

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# ============================================================
# 4. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

X_train = np.asarray(X_train, dtype=np.float32)
X_test = np.asarray(X_test, dtype=np.float32)

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])


# ============================================================
# 5. STANDARD SCALING FOR QDA
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ============================================================
# 6. INITIALIZE MODELS
# ============================================================

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42
    ),

    "EBM": ExplainableBoostingClassifier(
        random_state=42
    ),

    "QDA": QuadraticDiscriminantAnalysis(
        reg_param=0.1
    )
}


# ============================================================
# 7. TRAIN AND EVALUATE MODELS
# ============================================================

results = []

for name, model in models.items():

    print("\nTraining:", name)

    if name == "QDA":
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)

    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions) * 100

    precision = precision_score(
        y_test, predictions, zero_division=0
    ) * 100

    recall = recall_score(
        y_test, predictions, zero_division=0
    ) * 100

    f1 = f1_score(
        y_test, predictions, zero_division=0
    ) * 100

    results.append({
        "Model": name,
        "Accuracy (%)": accuracy,
        "Precision (%)": precision,
        "Recall (%)": recall,
        "F1 Score (%)": f1
    })

    print("Accuracy:", round(accuracy, 2), "%")


# ============================================================
# 8. TABNET MODEL
# ============================================================

print("\nTraining: TabNet")

tabnet = TabNetClassifier(
    seed=42,
    verbose=0
)

tabnet.fit(
    X_train=X_train,
    y_train=y_train.to_numpy(),
    eval_set=[(X_test, y_test.to_numpy())],
    eval_metric=["auc"],
    max_epochs=100,
    patience=15,
    batch_size=256,
    virtual_batch_size=64
)

tabnet_predictions = tabnet.predict(X_test)

accuracy = accuracy_score(
    y_test, tabnet_predictions
) * 100

precision = precision_score(
    y_test, tabnet_predictions, zero_division=0
) * 100

recall = recall_score(
    y_test, tabnet_predictions, zero_division=0
) * 100

f1 = f1_score(
    y_test, tabnet_predictions, zero_division=0
) * 100

results.append({
    "Model": "TabNet",
    "Accuracy (%)": accuracy,
    "Precision (%)": precision,
    "Recall (%)": recall,
    "F1 Score (%)": f1
})

print("TabNet Accuracy:", round(accuracy, 2), "%")


# ============================================================
# 9. MODEL COMPARISON TABLE
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy (%)",
    ascending=False
)

print("\n")
print("=" * 70)
print("FINAL MODEL ACCURACY COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))


# ============================================================
# 10. SAVE RESULTS
# ============================================================

results_df.to_csv(
    "model_accuracy_comparison.csv",
    index=False
)

print("\nResults saved successfully!")
print("File: model_accuracy_comparison.csv")


# ============================================================
# 11. FIND BEST MODEL
# ============================================================

best_model = results_df.iloc[0]

print("\nBEST PERFORMING MODEL")
print("=" * 50)

print("Model:", best_model["Model"])

print(
    "Accuracy:",
    round(best_model["Accuracy (%)"], 2),
    "%"
)


# ============================================================
# 12. ACCURACY COMPARISON GRAPH
# ============================================================

plt.figure(figsize=(11, 6))

bars = plt.bar(
    results_df["Model"],
    results_df["Accuracy (%)"]
)

plt.title(
    "CardioCare AI - Model Accuracy Comparison",
    fontsize=15
)

plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")

plt.ylim(0, 100)

plt.xticks(rotation=20)

plt.grid(axis="y", linestyle="--", alpha=0.5)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    "model_accuracy_comparison.png",
    dpi=300
)

plt.show()

print("\nAccuracy comparison graph saved successfully!")

print("\nMODEL COMPARISON COMPLETED!")