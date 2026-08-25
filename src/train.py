import mlflow
import joblib
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, roc_curve

# Import the full_pipeline from preprocessing.py
from src.preprocessing import full_pipeline

def run_training():
    # 1. Load the dataset and prepare features and target variable
    df_bank = pd.read_csv('data/creditcard.csv')
    df_model = df_bank.copy()
    
    X = df_model.drop(['Class', 'TransactionID'], axis=1)
    y = df_model['Class']

    # 2. Split dataset into Train and Test sets (stratified to handle class imbalance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Set up MLflow experiment tracking
    mlflow.set_experiment("fraud_detection_comparison")
    
    # Define models to train and compare
    models = {
        "logistic": LogisticRegression(max_iter=1000, random_state=42),
        "xgboost": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
    }

    evaluation_results = {}

    # 3. Train, evaluate and log each model
    for model_name, classifier in models.items():
        run_name = f"{model_name}_run"
        
        with mlflow.start_run(run_name=run_name):
            # Build pipeline combining preprocessing and the specific classifier
            model_pipeline = Pipeline([
                ('preprocessing_pipeline', full_pipeline),
                ('classifier', classifier)
            ])
            
            # Train the model
            model_pipeline.fit(X_train, y_train)
            
            # Predict probabilities for evaluation
            y_pred_proba = model_pipeline.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            # Store results for the final comparison
            evaluation_results[model_name] = {
                "pipeline": model_pipeline,
                "y_pred_proba": y_pred_proba,
                "roc_auc": roc_auc
            }
            
            # Print metrics to console
            print(f"\n--- {model_name.upper()} RESULTS ---")
            print(classification_report(y_test, model_pipeline.predict(X_test)))
            print(f"ROC-AUC: {roc_auc:.4f}")
            
            # Log parameters and metrics into MLflow
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("random_state", 42)
            mlflow.log_metric("roc_auc", roc_auc)
            
            # Save the trained model locally using joblib
            os.makedirs("models", exist_ok=True)
            model_path = f"models/{model_name}_pipeline.pkl"
            joblib.dump(model_pipeline, model_path)
            print(f"Model saved locally to: {model_path}")

    # 4. Comparative Evaluation & Generation of Comparative ROC Curve
    print("\n--- COMPARATIVE ANALYSIS ---")
    plt.figure(figsize=(8, 6))
    
    colors = {"logistic": "orange", "xgboost": "blue"}
    
    for model_name, res in evaluation_results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_pred_proba"])
        auc_score = res["roc_auc"]
        
        # Plot each model's ROC curve on the same graph
        plt.plot(
            fpr, tpr, 
            color=colors[model_name], 
            lw=2, 
            label=f"{model_name.capitalize()} (AUC = {auc_score:.4f})"
        )
        print(f"{model_name.capitalize()} AUC: {auc_score:.4f}")

    # Plot random guessing baseline line
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random Guessing (0.5)')
    
    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (TPR)', fontsize=12)
    plt.title('Model Comparison - ROC Curves', fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Save the comparative chart into the reports folder
    os.makedirs("reports", exist_ok=True)
    comparison_path = "reports/model_comparison_roc.png"
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Comparative ROC curve successfully saved to: {comparison_path}")

    # 5. Extract and Save Feature Importance (specifically for XGBoost model)
    print("\n--- GENERATING FEATURE IMPORTANCE CHART ---")
    xgboost_pipeline = evaluation_results["xgboost"]["pipeline"]
    xgboost_classifier = xgboost_pipeline.named_steps['classifier']

    if hasattr(xgboost_classifier, 'feature_importances_'):
        importances = xgboost_classifier.feature_importances_
        
        # Reconstruct exact transformed feature names based on preprocessing.py logic
        feature_names_transformed = []
        try:
            preprocessor_step = xgboost_pipeline.named_steps['preprocessing_pipeline'].named_steps['preprocessor']
            
            # 1. Numeric features (StandardScaler in order of numeric_features list)
            numeric_feats = ['Amount', 'DistanceToHome', 'Hour', 'CustomerAge', 'AmountPerDistance', 'IsNight']
            feature_names_transformed.extend(numeric_feats)
            
            # 2. Categorical features (OneHotEncoder categories)
            # We can extract the categories learned dynamically from the fitted OneHotEncoder
            ohe = preprocessor_step.named_transformers_['cat']
            cat_feats = ['Category', 'IsForeignTransaction']
            ohe_feature_names = ohe.get_feature_names_out(cat_feats).tolist()
            feature_names_transformed.extend(ohe_feature_names)
            
        except Exception as e:
            print(f"Could not extract dynamic names ({e}), falling back to generic names.")
            feature_names_transformed = [f"Feature_{i}" for i in range(len(importances))]

        # Ultimate safety fallback if dimensions still differ
        if len(feature_names_transformed) != len(importances):
            feature_names_transformed = [f"Feature_{i}" for i in range(len(importances))]

        # Create DataFrame and sort top 10 most important features
        feat_imp_df = pd.DataFrame({
            'Feature': feature_names_transformed,
            'Importance': importances
        }).sort_values(by='Importance', ascending=True).tail(10)
        
        # Plot horizontal bar chart
        plt.figure(figsize=(10, 6))
        plt.barh(feat_imp_df['Feature'], feat_imp_df['Importance'], color='teal')
        plt.xlabel('Relative Importance', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        plt.title('Top 10 Feature Importances - XGBoost Model', fontsize=14)
        plt.grid(True, alpha=0.3, axis='x')
        
        feat_importance_path = "reports/feature_importance.png"
        plt.savefig(feat_importance_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        plt.close()
        
        print(f"Feature importance chart successfully saved to: {feat_importance_path}")
        # Save the chart locally
        feat_importance_path = "reports/feature_importance.png"
        plt.savefig(feat_importance_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Log the chart as an artifact into the active MLflow run
        mlflow.log_artifact(feat_importance_path)
        print(f"Feature importance chart saved and logged to MLflow: {feat_importance_path}")

if __name__ == "__main__":
    run_training()