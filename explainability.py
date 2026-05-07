import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import joblib
import pandas as pd


# =========================
# LOAD MODEL
# =========================

model = joblib.load('models/best_model.pkl')
feature_cols = joblib.load('models/feature_columns.pkl')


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
# SHAP EXPLAINER
# =========================

explainer = shap.Explainer(model.predict, X_train)

shap_values = explainer(X_test)


# =========================
# GLOBAL FEATURE IMPORTANCE
# =========================

shap.summary_plot(
    shap_values,
    X_test,
    feature_names=feature_cols
)


# =========================
# LOCAL EXPLANATION
# =========================

shap.plots.waterfall(shap_values[0])


# =========================
# LIME EXPLANATION
# =========================

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train,
    feature_names=feature_cols,
    class_names=['Non-Diabetic', 'Diabetic'],
    mode='classification'
)

exp = lime_explainer.explain_instance(
    X_test[0],
    model.predict_proba,
    num_features=10
)

exp.show_in_notebook(show_table=True)
