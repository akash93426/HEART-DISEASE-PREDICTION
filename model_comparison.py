
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Locate project and results folders
project_folder = Path(__file__).resolve().parent
results_folder = project_folder / "results"

# Read model evaluation results
file_path = results_folder / "model_evaluation_results.csv"

if not file_path.exists():
    print("Error: model_evaluation_results.csv not found.")
    print("Run model_evaluation.py first.")
    raise SystemExit

df = pd.read_csv(file_path)

# Check required columns
required_columns = [
    "Model", "Accuracy", "Precision",
    "Recall", "F1_Score", "ROC_AUC"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    print("Missing columns:", missing_columns)
    raise SystemExit

# Convert metrics to percentages for plotting
metrics = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
plot_df = df.copy()
plot_df[metrics] = plot_df[metrics] * 100

# Chart 1: Accuracy comparison
plt.figure(figsize=(9, 5))
plt.bar(plot_df["Model"], plot_df["Accuracy"])
plt.title("Heart Disease Models - Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(results_folder / "accuracy_comparison.png", dpi=300)
plt.show()

# Chart 2: Precision, Recall and F1-score comparison
plot_df.plot(
    x="Model",
    y=["Precision", "Recall", "F1_Score"],
    kind="bar",
    figsize=(10, 6)
)
plt.title("Precision, Recall and F1-Score Comparison")
plt.xlabel("Model")
plt.ylabel("Score (%)")
plt.ylim(0, 100)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(results_folder / "precision_recall_f1_comparison.png", dpi=300)
plt.show()

# Chart 3: ROC-AUC comparison
plt.figure(figsize=(9, 5))
plt.bar(plot_df["Model"], plot_df["ROC_AUC"])
plt.title("Heart Disease Models - ROC-AUC Comparison")
plt.xlabel("Model")
plt.ylabel("ROC-AUC (%)")
plt.ylim(0, 100)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(results_folder / "roc_auc_comparison.png", dpi=300)
plt.show()

print("\nAll comparison charts created successfully!")
print("Charts saved in:", results_folder)

