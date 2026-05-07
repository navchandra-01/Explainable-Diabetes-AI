# Explainable AI-Driven Diabetes Risk Prediction System

## Features

- Advanced preprocessing
- KNN imputation
- SMOTE balancing
- Feature engineering
- XGBoost
- LightGBM
- CatBoost
- Stacking Ensemble
- SHAP Explainability
- LIME Explainability
- Streamlit Deployment
- Cross-dataset analysis

---

## Run Instructions

### Install Requirements

```bash

pip install -r requirements.txt
Train Model

python train.py
Run Explainability

python explainability.py
Run Evaluation

python evaluation.py
Launch Web App

streamlit run app.py
________________________________________
Expected Accuracy
Model	Accuracy
Random Forest	~83%
XGBoost	~86%
LightGBM	~85%
Stacking Ensemble	~88%


Future Work
•	Federated Learning
•	IoT integration
•	Real-time glucose monitoring
•	Deep learning transformers

---

# Cross-Dataset Generalization Study

Add this section inside train.py if required:

```python
# =========================
# CROSS DATASET GENERALIZATION
# =========================

from sklearn.metrics import accuracy_score

# Train on DS2
X1_train, X1_test, y1_train, y1_test, scaler1, cols1 = prepare_data(ds2)

stack_model.fit(X1_train, y1_train)

# Test on DS1
X2_train, X2_test, y2_train, y2_test, scaler2, cols2 = prepare_data(ds1)

preds = stack_model.predict(X2_test[:, :X1_train.shape[1]])

print('Cross Dataset Accuracy:')
print(accuracy_score(y2_test, preds))
