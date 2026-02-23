# 🤖 End-to-End ML Pipeline with MLflow & FastAPI

## Overview
A complete machine learning pipeline that predicts Data Science 
salary categories using MLflow for experiment tracking and 
FastAPI for model serving.

## Live API
(http://localhost:8000/docs)

## Architecture
Data → Feature Engineering → MLflow Experiment Tracking → 
Best Model Selection → FastAPI Endpoint → Predictions

## Models Compared
- Random Forest
- Gradient Boosting  
- Logistic Regression

All experiments tracked with MLflow — parameters, metrics, 
and artifacts logged automatically.

## Tech Stack
- Python, Scikit-learn, Pandas
- MLflow (experiment tracking)
- FastAPI (model serving)
- Docker (containerization)
- Uvicorn (ASGI server)

## How to Run

### Train the model
python train.py

### View MLflow dashboard
mlflow ui - http://127.0.0.1:5000
### Start the API
python api.py

### API Documentation
Visit http://localhost:8000/docs

## API Endpoints
- GET / — Health check
- GET /health — Status
- POST /predict — Make salary prediction
- GET /model-info — Model details

## Author
Kanupriya Guha | Data Science Portfolio | 2026
