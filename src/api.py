from contextlib import asynccontextmanager
import joblib
import os
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# Path to the trained model pipeline
MODEL_PATH = "models/xgboost_pipeline.pkl"

# Global variable to store the loaded model pipeline
model_pipeline = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained machine learning pipeline into memory upon application startup using lifespan."""
    global model_pipeline
    if os.path.exists(MODEL_PATH):
        try:
            model_pipeline = joblib.load(MODEL_PATH)
            print("Model pipeline successfully loaded from local storage!")
        except Exception as e:
            print(f"Error loading the model file: {str(e)}")
    else:
        print(f"Warning: No model found at path {MODEL_PATH}. Please run training first.")
    yield
    # Code exécuté à l'arrêt de l'application si nécessaire
    print("Shutting down API...")

# Initialize FastAPI application with professional metadata and the lifespan handler
app = FastAPI(
    title="Real-Time Fraud Detection API",
    description="Production-ready MLOps API for detecting fraudulent financial transactions.",
    version="1.0.0",
    lifespan=lifespan
)


class TransactionInput(BaseModel):
    """
    Pydantic model representing the input features engineered for your fraud detection pipeline.
    Includes explicit descriptions for binary flags and categorical options.
    """
    TransactionID: str = Field(..., description="Unique alphanumeric identifier for the transaction.")
    
    Amount: float = Field(..., ge=0.0, description="Monetary value of the transaction (must be >= 0).")
    
    Hour: int = Field(..., ge=0, le=23, description="Hour of the day when the transaction occurred (0 to 23 format).")
    
    CustomerAge: int = Field(..., ge=18, le=120, description="Age of the cardholder in years.")
    
    DistanceToHome: float = Field(..., ge=0.0, description="Physical distance in kilometers between the transaction location and the customer's home.")
    
    IsForeignTransaction: int = Field(
        ..., 
        ge=0, 
        le=1, 
        description="Binary flag indicating whether the transaction is foreign: "
                    "0 = Domestic transaction (local), "
                    "1 = Foreign transaction (international)."
    )
    
    Category: str = Field(
        ..., 
        description="Type or category of the merchant/purchase "
                    "(e.g., 'retail', 'electronics', 'travel', 'entertainment', etc.)."
    )


@app.get("/", tags=["General"])
def home():
    """Root endpoint to check API health status and direct users to documentation."""
    return {
        "status": "online",
        "message": "Welcome to the Fraud Detection API. Navigate to /docs for the interactive Swagger interface."
    }


@app.post("/predict", tags=["Prediction"])
def predict_fraud(transaction: TransactionInput):
    """
    Perform real-time fraud detection on a given transaction using engineered features.
    
    - **Returns**: Prediction status (Fraudulent or Legitimate) alongside the computed fraud probability.
    """
    if model_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model pipeline is not loaded on the server. Please check server logs."
        )
    
    try:
        # Convert incoming Pydantic validation model into a pandas DataFrame matching pipeline expectations
        input_data = pd.DataFrame([transaction.model_dump()])
        
        # Make predictions using the loaded pipeline
        prediction = model_pipeline.predict(input_data)[0]
        prediction_proba = model_pipeline.predict_proba(input_data)[0][1] # Probability of class 1 (Fraud)
        
        return {
            "is_fraud": int(prediction),
            "fraud_probability": float(prediction_proba),
            "status": "Fraudulent" if prediction == 1 else "Legitimate"
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"An error occurred during prediction processing: {str(e)}"
        )