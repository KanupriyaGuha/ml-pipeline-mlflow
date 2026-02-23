import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import mlflow
import mlflow.sklearn
import warnings
warnings.filterwarnings("ignore")

#-- Load Data --
print("Loading data...")
df = pd.read_csv('ds_salaries.csv')
print(f"Dataset shape: {df.shape}")
print(df.head())

#-- Feature Engineering --
print("\nEngineering features...")

# Create salary category - what we're predicting
# High salary = above median, Low saalry = below median
median_salary = df['salary_in_usd'].median()
df['salary_category'] = (df['salary_in_usd'] > median_salary).astype(int)
print(f"Median salary: ${median_salary:,.0f}")
print(f"High salary count: {df['salary_category'].sum()}")
print(f"Low salary count: {(df['salary_category'] == 0).sum()}")

# Encode categorical variables
le = LabelEncoder()

experience_encoded = le.fit_transform(df['experience_level'])
employment_encoded = le.fit_transform(df['employment_type'])
company_size_encoded = le.fit_transform(df['company_size'])

df = df.copy()
df.loc[:, 'experience_encoded'] = experience_encoded
df.loc[:, 'employment_encoded'] = employment_encoded
df.loc[:, 'company_size_encoded'] = company_size_encoded

print("Encoded columns added successfully")
print(df[['experience_encoded', 'employment_encoded', 'company_size_encoded']].head())

# Features for our model
features = [
    'experience_encoded',
    'employment_encoded',
    'remote_ratio',
    'company_size_encoded',
    'work_year'
]

X = df[features].copy()
y = df['salary_category'].copy()

print(f"\nFeatures: {features}")
print(f"X shape: {X.shape}, Y shape: {y.shape}")
print(f"y distribution: {y.value_counts().to_dict()}")

# -- Train Test Split --
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]}")
print(f"Test size: {X_test.shape[0]}")

# Scale features
scaler =StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -- MLflow Experiment Tracking --
mlflow.set_experiment("salary_prediction")

# Define models to compare
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42
    ),
    "Logistic Regression": LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42
    )

}

best_model = None
best_f1 = 0
best_model_name = ""

print("\n" + "="*50)
print("TRAINING MODELS WITH MLFLOW TRACKING")
print("="*50)

for model_name, model in models.items():
    print(f"\nTraining {model_name}...")
    
    with mlflow.start_run(run_name=model_name):
        
        # Train
        if model_name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Log parameters to MLflow
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("n_features", len(features))
        
        # Log metrics to MLflow
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)
        
        # Log model to MLflow
        mlflow.sklearn.log_model(model, model_name.replace(" ", "_"))
        
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        
        # Track best model
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = model_name

print ("\n" + "="*50)   
print(f"Best model: {best_model_name}")
print(f"Best F1 Score: {best_f1: .4f}")
print("="*50)

# -- Save Best Model --
import pickle
import os
os.makedirs('model', exist_ok=True)

with open('model/best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

with open('model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)


# Save feature names for API
with open('model/features.pkl', 'wb') as f:
    pickle.dump(features, f)


print("\n Best Model saved to model/best_model.pkl")
print(f"Median salary threshold: ${median_salary:,.0f}")
print("\nRun 'mlflow ui' to see experiment tracking dashboard!")
