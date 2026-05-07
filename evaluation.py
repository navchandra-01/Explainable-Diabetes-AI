import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve
from sklearn.metrics import auc
from sklearn.metrics import precision_recall_curve

import joblib


# =========================
# LOAD MODEL
# =========================

model = joblib.load('models/best_model.pkl')


# =========================
# LOAD DATA
# =========================

from preprocessing import load_datasets, clean_pima, prepare_data

_, ds2 = load_datasets(
    'data/Diabetes_detectionDS1.csv',
    'data/Diabetes_detectionDS2.csv'
)


ds2 = clean_pima(ds2)

X_train, X_test, y_train, y_test, scaler, feature_cols = prepare_data(ds2)


# =========================
# PREDICTIONS
# =========================

preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]


# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_test, preds)

plt.figure(figsize=(6, 5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.show()


# =========================
# ROC CURVE
# =========================

fpr, tpr, _ = roc_curve(y_test, probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()


# =========================
# PRECISION RECALL CURVE
# =========================

precision, recall, _ = precision_recall_curve(y_test, probs)

plt.figure(figsize=(7, 6))
plt.plot(recall, precision)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision Recall Curve')
plt.show()