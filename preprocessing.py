import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


# =========================
# LOAD DATASETS
# =========================

def load_datasets(ds1_path, ds2_path):
    ds1 = pd.read_csv(ds1_path)
    ds2 = pd.read_csv(ds2_path)

    return ds1, ds2


# =========================
# CLEAN PIMA DATASET
# =========================

def clean_pima(df):

    cols_with_invalid_zero = [
        'Glucose_Tolerance_Test_Result',
        'BloodPressure',
        'SkinThickness',
        'Insulin',
        'BMI'
    ]

    for col in cols_with_invalid_zero:
        df[col] = df[col].replace(0, np.nan)

    imputer = KNNImputer(n_neighbors=5)

    numerical_cols = df.columns.drop('Diabetes_Status')

    df[numerical_cols] = imputer.fit_transform(df[numerical_cols])

    # Feature Engineering
    df['Glucose_BMI_Ratio'] = (
        df['Glucose_Tolerance_Test_Result'] / df['BMI']
    )

    df['Age_Pregnancy_Ratio'] = (
        df['Age'] / (df['Pregnancies'] + 1)
    )

    df['Risk_Score'] = (
        0.4 * df['Glucose_Tolerance_Test_Result'] +
        0.3 * df['BMI'] +
        0.2 * df['Age'] +
        0.1 * df['BloodPressure']
    )

    return df


# =========================
# CLEAN DS1 DATASET
# =========================

def clean_ds1(df):

    categorical_cols = [
        'Gender',
        'Family_History',
        'Physical_Activity',
        'Smoking_Status',
        'Alcohol_Intake',
        'Stress_Level',
        'Hypertension',
        'Polycystic_Ovary_Syndrome',
        'Thyroid_Condition'
    ]

    numerical_cols = [
        col for col in df.columns
        if col not in categorical_cols + ['Diabetes_Status']
    ]

    # Fill categorical missing values
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Fill numerical missing values
    for col in numerical_cols:
        df[col] = df[col].fillna(df[col].median())

    # Ordinal Encoding
    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)

    df[categorical_cols] = encoder.fit_transform(df[categorical_cols])

    # Feature Engineering
    df['Glucose_BMI_Ratio'] = (
        df['Fasting_Blood_Sugar'] / df['BMI']
    )

    df['Lifestyle_Risk'] = (
        df['Smoking_Status'] +
        df['Alcohol_Intake'] +
        df['Stress_Level']
    )

    df['Risk_Score'] = (
        0.4 * df['Fasting_Blood_Sugar'] +
        0.3 * df['BMI'] +
        0.2 * df['Age'] +
        0.1 * df['Cholesterol_Level']
    )

    return df


# =========================
# PREPARE TRAIN TEST
# =========================

def prepare_data(df, target_col='Diabetes_Status'):

    X = df.drop(target_col, axis=1)
    y = df[target_col]

    # Convert labels
    if y.dtype == 'object':
        y = y.map({'No': 0, 'Yes': 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=42)

    X_train_smote, y_train_smote = smote.fit_resample(
        X_train_scaled,
        y_train
    )

    return (
        X_train_smote,
        X_test_scaled,
        y_train_smote,
        y_test,
        scaler,
        X.columns
    )