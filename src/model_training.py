import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb

def train_models(X, y):
    models = {
        'logistic': LogisticRegression(random_state=42, max_iter=1000),
        'xgboost': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
        'lightgbm': lgb.LGBMClassifier(random_state=42, verbose=-1)
    }
    
    results = {}
    fitted_models = {}
    
    print("Training models...")
    for name, model in models.items():
        # Cross validation
        scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
        results[name] = scores.mean()
        
        # Fit on full data
        model.fit(X, y)
        fitted_models[name] = model
        
        print(f"{name}: {scores.mean():.4f} (+/- {scores.std()*2:.4f})")
    
    # Find best model
    best_name = max(results, key=results.get)
    best_model = fitted_models[best_name]
    
    print(f"\nBest model: {best_name} ({results[best_name]:.4f})")
    
    return best_model, fitted_models, results

def make_predictions(models, X_test):
    # Simple ensemble: average all predictions
    predictions = []
    for model in models.values():
        pred = model.predict_proba(X_test)[:, 1]
        predictions.append(pred)
    
    return np.mean(predictions, axis=0)

if __name__ == "__main__":
    from preprocessing import load_data, preprocess_data
    
    train, test = load_data()
    X, y, X_test, ids = preprocess_data(train, test)
    
    best_model, all_models, scores = train_models(X, y)
    predictions = make_predictions(all_models, X_test)
    
    print(f"Prediction range: {predictions.min():.4f} - {predictions.max():.4f}")