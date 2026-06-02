Credit Risk Prediction Platform
Project Overview

This project is an AI-powered credit risk prediction system built using the Home Credit Default Risk dataset. It predicts whether a loan applicant is likely to default and provides explainable AI insights.

Features
Exploratory Data Analysis (EDA)
Machine Learning model for credit risk prediction
Explainable AI using SHAP
Talk-to-data interface using query-based analysis
Dockerized deployment
Streamlit / Flask based web interface
Tech Stack
Python
Pandas, NumPy
Scikit-learn
SHAP (Explainability)
Streamlit / Flask
Docker & Docker Compose
Setup Instructions
1. Clone Repository
git clone https://github.com/KNT-ux/Neostats_credit_risk.git
cd Neostats_credit_risk
2. Install Dependencies
pip install -r requirements.txt
3. Run using Docker
docker compose up --build
Access Application

Open in browser:

http://localhost:8501
Project Structure
Neostats_credit_risk/
│-- app.py
│-- requirements.txt
│-- Dockerfile
│-- docker-compose.yml
│-- train_and_save.py
│-- /documents
Output
Loan default prediction
Risk probability score
Explainable feature contributions using SHAP
Deployment

The application is containerized using Docker and can be run using Docker Compose for consistent environment setup.
