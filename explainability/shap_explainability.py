
from pathlib import Path

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

# 1. Locate project folders
project_folder = Path(__file__).resolve().parent.parent
explainability_folder = Path(__file__).resolve().parent
models_folder = project_folder / "models"
data_path = project_folder / "data" / "heart_disease_cleaned.csv"

# 2. Locate saved model and feature names
model_path = models_folder / "ebm_model.joblib"
feature_names_path = models_folder / "ebm_feature_names.joblib"

# 3. Check required files
if not data_path.exists():
    raise FileNotFoundError(f"Dataset not found: {data_path}")

if not model_path.exists():
    raise FileNotFoundError(f"Saved EBM model not found: {model_path}")

if not feature_names_path.exists():
    raise FileNotFoundError(
        f"Feature names file not found: {feature_names_path}"
    )

# 4. Load cleaned dataset
data = pd.read_csv(data_path)

if "HeartDisease" not in data.columns:
    raise ValueError("The dataset must contain a HeartDisease column.")

X = data.drop(columns=["HeartDisease"])

print("Dataset loaded successfully!")
print("Original dataset shape:", X.shape)

# 5. Apply the same encoding used during EBM training
X = pd.get_dummies(X, drop_first=True)

# 6. Load feature names saved during training
feature_names = joblib.load(feature_names_path)

# Match the exact training columns and their order
X = X.reindex(columns=feature_names, fill_value=0)

# Ensure the data passed to SHAP is numeric
X = X.apply(pd.to_numeric, errors="coerce")
X = X.fillna(0).astype("float64")

print("Processed dataset shape:", X.shape)

# 7. Load saved EBM model
model = joblib.load(model_path)

print("Saved EBM model loaded successfully!")

# 8. Select records to explain
sample_size = min(20, len(X))
sample = X.iloc[:sample_size].copy()

# Use a small background sample to reduce computation
background_size = min(30, len(X))
background = shap.sample(
    X,
    background_size,
    random_state=42
)

background = pd.DataFrame(
    background,
    columns=feature_names
).astype("float64")

sample = sample.astype("float64")

print("Records selected for explanation:", len(sample))
print("Creating SHAP explainer...")

# 9. Create a prediction function for the positive class
def predict_heart_disease(values):
    values_df = pd.DataFrame(
        values,
        columns=feature_names
    ).astype("float64")

    return model.predict_proba(values_df)[:, 1]


# 10. Calculate SHAP values
explainer = shap.Explainer(
    predict_heart_disease,
    background,
    algorithm="permutation"
)

shap_values = explainer(
    sample,
    max_evals=2 * len(feature_names) + 1
)

print("SHAP values calculated successfully!")

# 11. Create feature-importance plot
feature_plot_path = (
    explainability_folder / "ebm_shap_feature_importance.png"
)

shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.tight_layout()
plt.savefig(
    feature_plot_path,
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("Feature-importance plot saved to:")
print(feature_plot_path)

# 12. Create SHAP summary plot
summary_plot_path = (
    explainability_folder / "ebm_shap_summary_plot.png"
)

shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.tight_layout()
plt.savefig(
    summary_plot_path,
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("SHAP summary plot saved to:")
print(summary_plot_path)

print("\nSHAP explainability completed successfully!")

