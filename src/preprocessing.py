import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_data():
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    return train, test

def preprocess_data(train, test):
    # Separate features and target
    X = train.drop(['id', 'y'], axis=1)
    y = train['y']
    X_test = test.drop(['id'], axis=1)
    
    # Handle categorical features
    cat_cols = X.select_dtypes(include=['object']).columns
    
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        
        # Handle unseen categories in test
        X_test_col = X_test[col].astype(str)
        mask = X_test_col.isin(le.classes_)
        X_test.loc[mask, col] = le.transform(X_test_col[mask])
        X_test.loc[~mask, col] = 0  # Unknown categories as 0
        
        encoders[col] = le
    
    # Fill missing values (if any)
    X = X.fillna(X.median())
    X_test = X_test.fillna(X_test.median())
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_test_scaled = scaler.transform(X_test)
    
    return X_scaled, y, X_test_scaled, test['id']

if __name__ == "__main__":
    train, test = load_data()
    X, y, X_test, ids = preprocess_data(train, test)
    print(f"Processed data shapes: X={X.shape}, y={y.shape}, X_test={X_test.shape}")