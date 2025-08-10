# Bank Classification - Kaggle Playground Series S5E8

A machine learning project for binary classification of bank customers using ensemble methods. This project demonstrates end-to-end ML pipeline development for a Kaggle competition.

## 🎯 Project Overview

This project tackles a binary classification problem using a bank dataset from Kaggle Playground Series Season 5 Episode 8. The goal is to predict whether a customer will subscribe to a term deposit based on various demographic and behavioral features.

**Competition Link**: [Playground Series - S5E8](https://www.kaggle.com/competitions/playground-series-s5e8)

## 🛠️ Technical Approach

### Data Preprocessing
- **Missing Value Treatment**: Median imputation for numerical, mode for categorical
- **Feature Engineering**: Created interaction terms and binned continuous variables
- **Encoding**: Label encoding for categorical variables
- **Scaling**: StandardScaler for numerical features

### Models Tested
1. **Logistic Regression**: Baseline linear model with regularization
2. **XGBoost**: Gradient boosting with optimized parameters
3. **LightGBM**: Fast gradient boosting implementation
4. **Ensemble**: Simple averaging of all models

### Model Selection
- 5-fold stratified cross-validation
- ROC-AUC as evaluation metric
- Best model selected based on CV performance

## 📁 Project Structure

```
bank-classification/
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── src/
│   ├── preprocessing.py      # Data preprocessing pipeline
│   ├── model_training.py     # Model training and evaluation
|   ├── main_pipeline.py      # Complete pipeline script
|   └── data_exploration.py   # Make sure data is ready
├── output/
│   └── submission.csv        # Final Kaggle submission
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🚀 Quick Start

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter xgboost lightgbm kaggle
```

### Setup Kaggle API
1. Create account on kaggle.com
2. Go to Account → API → Create New Token
3. Place `kaggle.json` in `~/.kaggle/` directory

### Download Data & Run Pipeline
```bash
# Download competition data
kaggle competitions download -c playground-series-s5e8
mkdir data && unzip playground-series-s5e8.zip -d data/

# Run complete pipeline
python main_pipeline.py
```

The pipeline will automatically:
- Preprocess the data
- Train multiple models
- Generate predictions
- Create submission file
- Save performance report

## 💡 Key Features

### Automated Pipeline
- Complete end-to-end automation from raw data to submission
- Error handling and validation
- Performance reporting and model saving

### Feature Engineering
- Smart missing value imputation
- Interaction term creation
- Feature binning for continuous variables
- Proper handling of categorical variables

### Model Ensemble
- Multiple model comparison
- Automatic best model selection
- Ensemble methods with simple averaging
- Cross-validation for robust evaluation

## 📈 Model Performance Details

All models were evaluated using 5-fold stratified cross-validation with ROC-AUC as the primary metric. The ensemble approach typically provides the most robust performance by combining predictions from multiple diverse models.

### Feature Importance
The most predictive features typically include:
- Duration of contact
- Previous campaign outcomes
- Customer demographics
- Account balance information

## 🔄 Reproducibility

All code uses fixed random seeds (42) to ensure reproducible results. The preprocessing pipeline handles edge cases and maintains consistency between training and test data.

## 📝 Lessons Learned

1. **Data Quality**: Proper handling of missing values is crucial for model performance
2. **Feature Engineering**: Simple interaction terms can significantly boost performance
3. **Model Selection**: Ensemble methods often outperform individual models
4. **Cross-Validation**: Proper CV strategy is essential for reliable model evaluation

## 🔧 Future Improvements

- Advanced feature selection techniques
- Hyperparameter tuning with Optuna/GridSearch
- Advanced ensemble methods (stacking, blending)
- Feature interaction analysis
- Model interpretability analysis
