import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

print(f"Train: {train.shape}, Test: {test.shape}")
print(f"Target split: {train.y.value_counts(normalize=True)}")

# Quick look at features
print(f"\nFeature types:")
print(f"Numeric: {train.select_dtypes(include=[np.number]).columns.tolist()}")
print(f"Categorical: {train.select_dtypes(include=['object']).columns.tolist()}")

# Missing values
print(f"\nMissing values: {train.isnull().sum().sum()}")

# What correlates with target
numeric_cols = train.select_dtypes(include=[np.number]).columns
corrs = train[numeric_cols].corrwith(train.y).abs().sort_values(ascending=False)
print(f"\nTop correlations:")
print(corrs.head())

# Quick plots
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Target distribution
train.y.value_counts().plot(kind='pie', ax=axes[0], autopct='%1.1f%%')
axes[0].set_title('Target Distribution')

# Best correlated feature distribution
best_feature = corrs.index[1]  # Skip 'y' itself
train[best_feature].hist(bins=30, ax=axes[1])
axes[1].set_title(f'{best_feature} distribution')

# Correlation heatmap of top features
top_features = corrs.head(6).index.tolist()
if 'y' not in top_features:
    top_features.append('y')
sns.heatmap(train[top_features].corr(), annot=True, ax=axes[2])
axes[2].set_title('Feature Correlations')

plt.tight_layout()
plt.show()

print(f"\nDataset looks ready for modeling!")