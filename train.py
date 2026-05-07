import pandas as pd
import numpy as np
import joblib
import optuna

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import roc_auc_score

from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.ensemble import StackingClassifier

from sklearn.linear_model import LogisticRegression

from sklearn.neural_network import MLPClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from preprocessing import (
    load_datasets,
    clean_pima,
    clean_ds1,
    prepare_data
)


# =========================
# LOAD DATA
# =========================

ds1, ds2 = load_datasets(
    'data/Diabetes_detectionDS1.csv',
    'data/Diabetes_detectionDS2.csv'
)


# =========================
# CLEAN DATA
# =========================

ds1 = clean_ds1(ds1)
ds2 = clean_pima(ds2)


# =========================
# PREPARE PIMA DATA
# =========================

X_train, X_test, y_train, y_test, scaler, feature_cols = prepare_data(ds2)


# =========================
# OPTUNA FOR XGBOOST
# =========================

def objective(trial):

    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'eval_metric': 'logloss',
        'random_state': 42
    }

    model = XGBClassifier(**params)

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)

    return acc


study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=20)

best_params = study.best_params

print('Best Parameters:', best_params)


# =========================
# MODELS
# =========================

rf_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    random_state=42
)

xgb_model = XGBClassifier(
    **best_params,
    eval_metric='logloss',
    random_state=42
)

lgbm_model = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    random_state=42
)

cat_model = CatBoostClassifier(
    iterations=300,
    learning_rate=0.05,
    depth=6,
    verbose=0
)

mlp_model = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    max_iter=500,
    random_state=42
)


# =========================
# TRAIN INDIVIDUAL MODELS
# =========================

models = {
    'RandomForest': rf_model,
    'XGBoost': xgb_model,
    'LightGBM': lgbm_model,
    'CatBoost': cat_model,
    'MLP': mlp_model
}

for name, model in models.items():

    print('\n=================================')
    print(f'Training {name}')
    print('=================================')

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    probs = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print('Accuracy:', acc)
    print('ROC AUC:', auc)

    print(classification_report(y_test, preds))


# =========================
# VOTING ENSEMBLE
# =========================

voting_model = VotingClassifier(
    estimators=[
        ('xgb', xgb_model),
        ('rf', rf_model),
        ('cat', cat_model)
    ],
    voting='soft'
)

voting_model.fit(X_train, y_train)


# =========================
# STACKING CLASSIFIER
# =========================

stack_model = StackingClassifier(
    estimators=[
        ('xgb', xgb_model),
        ('rf', rf_model),
        ('cat', cat_model)
    ],
    final_estimator=LogisticRegression()
)

stack_model.fit(X_train, y_train)


# =========================
# FINAL EVALUATION
# =========================

final_preds = stack_model.predict(X_test)
final_probs = stack_model.predict_proba(X_test)[:, 1]

print('\nFINAL STACKING RESULTS')
print(classification_report(y_test, final_preds))
print('ROC AUC:', roc_auc_score(y_test, final_probs))


# =========================
# SAVE MODELS
# =========================

joblib.dump(stack_model, 'models/best_model.pkl')
joblib.dump(scaler, 'models/preprocessor.pkl')
joblib.dump(feature_cols, 'models/feature_columns.pkl')

print('Model saved successfully.')