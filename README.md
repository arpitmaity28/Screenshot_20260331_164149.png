# Infrastructure Risk & Procurement Delay Prediction System

A machine learning-driven decision system designed to predict procurement delays and quantify downstream project risk in infrastructure projects.

---

## Key Capabilities

- Predicts probability of procurement delays
- Estimates expected delay in days
- Simulates project-level delay propagation using Monte Carlo methods
- Generates actionable recommendations for risk mitigation

---

## System Architecture

1. Data Generation / Loading  
2. Feature Engineering  
3. ML Model Training (Classification + Regression)  
4. Risk Simulation  
5. Decision Engine  

---

## Models Used

- Logistic Regression / XGBoost (Delay Classification)
- Linear Regression / XGBoost (Delay Prediction)

---

## Outputs

- Probability of delay  
- Expected delay duration  
- Project-level delay impact  
- Risk classification (Low / Medium / High)  
- Recommended actions  

---

## How to Run

```bash
pip install -r requirements.txt
python src/main_demo.py
