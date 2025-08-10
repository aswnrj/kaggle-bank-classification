import pandas as pd
import os
from preprocessing import load_data, preprocess_data
from model_training import train_models, make_predictions

def main():
    # Create output folder
    if not os.path.exists('output'):
        os.makedirs('output')
    
    print("Loading and preprocessing data...")
    train, test = load_data()
    X, y, X_test, test_ids = preprocess_data(train, test)
    
    print(f"Data ready: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target balance: {y.mean():.3f}")
    
    # Train models
    best_model, all_models, scores = train_models(X, y)
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = make_predictions(all_models, X_test)
    
    # Create submission
    submission = pd.DataFrame({
        'id': test_ids,
        'y': predictions
    })
    submission.to_csv('output/submission.csv', index=False)
    
    print(f"\nSubmission saved! Prediction mean: {predictions.mean():.4f}")
    print("Upload output/submission.csv to Kaggle")

if __name__ == "__main__":
    main()