import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def encode_columns(df, cols):
    """Label encode specified columns."""
    le = LabelEncoder()
    for col in cols:
        df[col] = le.fit_transform(df[col])
    return df

def scale_columns(df, cols):
    """Scale numeric columns using StandardScaler."""
    scaler = StandardScaler()
    df[cols] = scaler.fit_transform(df[cols])
    return df

def preprocess(df):
    # Drop unwanted columns
    df = df.drop('customerID', axis=1)

    # Convert TotalCharges to numeric and fill missing
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)

    # Encode binary categorical columns
    binary_cols = [
        'gender', 'Partner', 'Dependents', 'PhoneService',
        'OnlineSecurity', 'OnlineBackup', 'PaperlessBilling',
        'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'Churn'
    ]
    df = encode_columns(df, binary_cols)

    # Encode multi-category columns
    multi_cols = ['MultipleLines', 'InternetService', 'Contract', 'PaymentMethod']
    df = encode_columns(df, multi_cols)

    # Scale numerical columns
    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    df = scale_columns(df, numeric_cols)

    return df
