# api.py
from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
import uvicorn

# Load model and scaler
with open('model/best_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('model/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Initialize FastAPI app
app = FastAPI(
    title="Salary Prediction API",
    description="Predicts whether a Data Science role is high or low salary based on job features",
    version="1.0.0"
)

# Input schema
class JobFeatures(BaseModel):
    experience_level: int  # 0=Entry, 1=Mid, 2=Senior, 3=Executive
    employment_type: int   # 0=Contract, 1=Freelance, 2=Full-time, 3=Part-time
    remote_ratio: int      # 0=Onsite, 50=Hybrid, 100=Remote
    company_size: int      # 0=Large, 1=Medium, 2=Small
    work_year: int         # 2020-2023

class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    message: str

@app.get("/")
def root():
    return {
        "message": "Salary Prediction API is running",
        "author": "Kanupriya Guha",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionResponse)
def predict(features: JobFeatures):
    
    # Prepare input
    input_data = np.array([[
        features.experience_level,
        features.employment_type,
        features.remote_ratio,
        features.company_size,
        features.work_year
    ]])
    
    # Predict
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    confidence = float(max(probability))
    
    # Format response
    if prediction == 1:
        result = "High Salary"
        message = f"This role is predicted to be ABOVE the median Data Science salary with {confidence:.1%} confidence"
    else:
        result = "Low Salary"
        message = f"This role is predicted to be BELOW the median Data Science salary with {confidence:.1%} confidence"
    
    return PredictionResponse(
        prediction=result,
        confidence=confidence,
        message=message
    )

@app.get("/model-info")
def model_info():
    return {
        "model_type": str(type(model).__name__),
        "features": [
            "experience_level (0=Entry, 1=Mid, 2=Senior, 3=Executive)",
            "employment_type (0=Contract, 1=Freelance, 2=Full-time, 3=Part-time)",
            "remote_ratio (0=Onsite, 50=Hybrid, 100=Remote)",
            "company_size (0=Large, 1=Medium, 2=Small)",
            "work_year (2020-2023)"
        ],
        "target": "salary_category (0=Below Median, 1=Above Median)"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)