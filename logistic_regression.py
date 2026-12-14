
# 1. Import libraries
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 2. Load the dataset
df = pd.read_excel("data/Heart_disease dataset.xlsx")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 3. Handle invalid zero values
df["Cholesterol"] = df["Cholesterol"].replace(0, float("nan"))
df["RestingBP"] = df["RestingBP"].replace(0, float("nan"))

# 4. Separate input features and target
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

# 5. Select numerical and categorical columns
numerical_columns = [
    "Age",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "MaxHR",
    "Oldpeak"
]

categorical_columns = [
    "Sex",
    "ChestPainType",
    "RestingECG",
    "ExerciseAngina",
    "ST_Slope"
]

# 6. Prepare numerical data
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 7. Prepare categorical data
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 8. Combine preprocessing steps
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# 9. Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 10. Create the Logistic Regression model
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 11. Train the model
model.fit(X_train, y_train)

print("\nLogistic Regression training completed!")

# 12. Predict heart disease outcomes
y_pred = model.predict(X_test)

# 13. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL: LOGISTIC REGRESSION")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

