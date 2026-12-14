
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score, f1_score

from xgboost import XGBClassifier


# STEP 1: Load dataset
print("Loading dataset...", flush=True)

data = pd.read_excel("data/Heart_disease dataset.xlsx")

print("Dataset loaded successfully!", data.shape, flush=True)


# STEP 2: Clean invalid values
data["Cholesterol"] = data["Cholesterol"].replace(0, float("nan"))
data["RestingBP"] = data["RestingBP"].replace(0, float("nan"))

X = data.drop("HeartDisease", axis=1)
y = data["HeartDisease"]


# STEP 3: Identify columns
numerical_features = [
    "Age", "RestingBP", "Cholesterol",
    "FastingBS", "MaxHR", "Oldpeak"
]

categorical_features = [
    "Sex", "ChestPainType", "RestingECG",
    "ExerciseAngina", "ST_Slope"
]


# STEP 4: Preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])


# STEP 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train), flush=True)
print("Testing records:", len(X_test), flush=True)


# STEP 6: Define models and smaller parameter searches
models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000),
        {
            "model__C": [0.1, 1, 10]
        }
    ),

    "Random Forest": (
        RandomForestClassifier(random_state=42, n_jobs=1),
        {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10],
            "model__min_samples_split": [2, 5]
        }
    ),

    "SVM": (
        SVC(),
        {
            "model__C": [0.1, 1, 10],
            "model__kernel": ["rbf", "linear"]
        }
    ),

    "XGBoost": (
        XGBClassifier(
            random_state=42,
            eval_metric="logloss",
            n_jobs=1
        ),
        {
            "model__n_estimators": [100, 200],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1]
        }
    ),

    "Extra Trees": (
        ExtraTreesClassifier(random_state=42, n_jobs=1),
        {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10]
        }
    )
}


# STEP 7: Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []


# STEP 8: Tune each model
for name, (model, parameters) in models.items():

    print("\n" + "=" * 50, flush=True)
    print("Tuning model:", name, flush=True)
    print("=" * 50, flush=True)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameters,
        scoring="accuracy",
        cv=cv,
        n_jobs=1,
        verbose=1,
        refit=True
    )

    try:
        search.fit(X_train, y_train)

        predictions = search.predict(X_test)

        accuracy = accuracy_score(y_test, predictions) * 100
        recall = recall_score(y_test, predictions) * 100
        f1 = f1_score(y_test, predictions) * 100

        print("Best parameters:", search.best_params_, flush=True)
        print(
            f"Cross-validation accuracy: {search.best_score_ * 100:.2f}%",
            flush=True
        )
        print(f"Test accuracy: {accuracy:.2f}%", flush=True)
        print(f"Test recall: {recall:.2f}%", flush=True)
        print(f"Test F1-score: {f1:.2f}%", flush=True)

        results.append({
            "Model": name,
            "Cross_Validation_Accuracy": round(
                search.best_score_ * 100, 2
            ),
            "Test_Accuracy": round(accuracy, 2),
            "Recall": round(recall, 2),
            "F1_Score": round(f1, 2),
            "Best_Parameters": str(search.best_params_)
        })

        # Save progress after each model
        pd.DataFrame(results).to_csv(
            "hyperparameter_tuning_results.csv",
            index=False
        )

        print("Progress saved.", flush=True)

    except Exception as error:
        print(f"Error while tuning {name}: {error}", flush=True)


# STEP 9: Display final results
if results:
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Cross_Validation_Accuracy",
        ascending=False
    )

    print("\n\nFINAL MODEL COMPARISON", flush=True)
    print(results_df.to_string(index=False), flush=True)

    results_df.to_csv(
        "hyperparameter_tuning_results.csv",
        index=False
    )

    print(
        "\nResults saved to hyperparameter_tuning_results.csv",
        flush=True
    )

else:
    print("No models completed successfully. Check the errors above.")



