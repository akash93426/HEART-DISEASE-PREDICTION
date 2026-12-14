
import pandas as pd
from pathlib import Path

# Locate the project and results folders
project_folder = Path(__file__).resolve().parent
results_folder = project_folder / "results"

# Result files for the five models
model_files = {
    "EBM": "ebm_results.csv",
    "QDA": "qda_results.csv",
    "Random Forest": "random_forest_results.csv",
    "TabNet": "tabnet_results.csv",
    "XGBoost": "xgboost_results.csv"
}

all_results = []

# Load available model results
for model_name, filename in model_files.items():
    file_path = results_folder / filename

    if file_path.exists():
        df = pd.read_csv(file_path)
        df["Model"] = model_name
        all_results.append(df)
        print(f"Loaded results for {model_name}")
    else:
        print(f"Result file not found: {filename}")

# Combine and save the evaluation results
if all_results:
    evaluation_df = pd.concat(all_results, ignore_index=True)

    print("\n===== HEART DISEASE MODEL EVALUATION =====")
    print(evaluation_df.to_string(index=False))

    # Save the evaluation results
    output_path = results_folder / "model_evaluation_results.csv"
    evaluation_df.to_csv(output_path, index=False)

    print("\nEvaluation results saved successfully!")
    print("Saved to:", output_path)

else:
    print("\nNo model result files were found.")
    print("Please check the filenames inside the results folder.")

