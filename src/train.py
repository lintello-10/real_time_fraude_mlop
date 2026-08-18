import mlflow
import joblib
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score

# Import the full_pipeline from preprocessing.py
from src.preprocessing import full_pipeline

def run_training(model_name="xgboost"):
    # Loading the dataset and preparing features and target variable
    df_bank = pd.read_csv('data/creditcard.csv')
    df_model = df_bank.copy()
    
    X = df_model.drop(['Class', 'TransactionID'], axis=1)
    y = df_model['Class']

    # Splitting Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Selecting and instantiating the model with its hyperparameters
    if model_name == "logistic":
        max_iter = 1000
        random_state = 42
        classifier = LogisticRegression(max_iter=max_iter, random_state=random_state)
        run_name = "logistic_regression_baseline"
    elif model_name == "xgboost":
        n_estimators = 100
        learning_rate = 0.1
        random_state = 42
        classifier = XGBClassifier(n_estimators=n_estimators, learning_rate=learning_rate, random_state=random_state)
        run_name = "xgboost_model"
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    # Associating the preprocessing pipeline with the selected classifier
    model_pipeline = Pipeline([
        ('preprocessing_pipeline', full_pipeline),
        ('classifier', classifier)
    ])

    # Tracking the experiment with MLflow
    mlflow.set_experiment("fraud_detection_comparison")
    
    with mlflow.start_run(run_name=run_name):
        # Training
        model_pipeline.fit(X_train, y_train)
        
        # Evaluation
        y_pred_proba = model_pipeline.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        print("Distribution of y_test:", y_test.value_counts().to_dict())
        print(classification_report(y_test, model_pipeline.predict(X_test)))
        
        # Logging parameters based on the chosen model
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("random_state", 42)
        
        if model_name == "xgboost":
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("learning_rate", learning_rate)
        elif model_name == "logistic":
            mlflow.log_param("max_iter", max_iter)
            
        # Logging metrics
        mlflow.log_metric("roc_auc", roc_auc)
        
        # Saving the complete model locally in the models/ directory using joblib
        os.makedirs("models", exist_ok=True)
        model_path = f"models/{model_name}_pipeline.pkl"
        joblib.dump(model_pipeline, model_path)
        
        print(f"{model_name.capitalize()} trained successfully! ROC-AUC: {roc_auc:.4f}")
        print(f"Model saved locally to: {model_path}")
        print(f"Columns features: {X.columns.tolist()}")

if __name__ == "__main__":
    run_training(model_name="xgboost")
