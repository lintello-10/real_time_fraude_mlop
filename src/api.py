from contextlib import asynccontextmanager
import joblib
import os
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
from datetime import datetime
import json
from pathlib import Path

# Path to the trained model pipeline
MODEL_PATH = "models/xgboost_pipeline.pkl"

# Global variables to store the loaded model pipeline
model_pipeline = None

# Persistent telemetry storage file (absolute path from project root)
BASE_DIR = Path(__file__).resolve().parent.parent
HISTORY_FILE = BASE_DIR / "data" / "history.json"
HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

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
    """
    TransactionID: str = Field(..., description="Unique alphanumeric identifier for the transaction.")
    Amount: float = Field(..., ge=0.0, description="Monetary value of the transaction (must be >= 0).")
    Hour: int = Field(..., ge=0, le=23, description="Hour of the day when the transaction occurred (0 to 23 format).")
    CustomerAge: int = Field(..., ge=18, le=120, description="Age of the cardholder in years.")
    DistanceToHome: float = Field(..., ge=0.0, description="Physical distance in kilometers.")
    IsForeignTransaction: int = Field(..., ge=0, le=1, description="Binary flag indicating foreign transaction.")
    Category: str = Field(..., description="Type or category of the merchant/purchase.")


def save_to_history(record: dict):
    """Utility function to safely persist telemetry records into JSON storage with a strict window limit."""
    history = []
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r") as f:
                history = json.load(f)
        except:
            history = []
    
    history.insert(0, record)
    # Keep up to 50 items maximum to maintain a lightweight, fast, and clean dashboard
    if len(history) > 50:
        history = history[:50]
        
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=4)


@app.get("/", tags=["General"])
def home():
    """Root endpoint to check API health status."""
    return {
        "status": "online",
        "message": "Welcome to the Fraud Detection API. Navigate to /docs for the interactive Swagger interface."
    }


@app.post("/predict", tags=["Prediction"])
def predict_fraud(transaction: TransactionInput):
    """Perform real-time fraud detection and log the payload into persistent telemetry."""
    if model_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model pipeline is not loaded on the server. Please check server logs."
        )
    
    try:
        input_data = pd.DataFrame([transaction.model_dump()])
        
        prediction = model_pipeline.predict(input_data)[0]
        prediction_proba = model_pipeline.predict_proba(input_data)[0][1]
        
        status_label = "Fraudulent" if prediction == 1 else "Legitimate"

        # Build telemetry record and save it persistently
        record = {
            "Timestamp": datetime.now().strftime("%H:%M:%S"),
            "TransactionID": transaction.TransactionID,
            "Amount": transaction.Amount,
            "Fraud Probability": float(prediction_proba),
            "Status": status_label,
            "Category": transaction.Category
        }
        save_to_history(record)
        
        return {
            "is_fraud": int(prediction),
            "fraud_probability": float(prediction_proba),
            "status": status_label
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"An error occurred during prediction processing: {str(e)}"
        )


@app.get("/history", tags=["Telemetry"])
def get_history():
    """Endpoint to fetch live transaction history for the Streamlit dashboard."""
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r") as f:
                return {"history": json.load(f)}
        except:
            return {"history": []}
    return {"history": []}


@app.delete("/history/reset", tags=["Telemetry"])
def reset_history():
    """Endpoint to completely clear and reset the simulation telemetry history."""
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "w") as f:
                json.dump([], f)
            return {"status": "success", "message": "History telemetry cleared."}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    return {"status": "success", "message": "No history file to clear."}