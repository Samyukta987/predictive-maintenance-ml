import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (mean_squared_error, r2_score,
                              accuracy_score, classification_report, confusion_matrix)

# Load dataset
df = pd.read_csv("rotating_machinery_dataset.csv")

# Select features — voltage_volt removed (low correlation with fault)
features = ['vibration_x','vibration_y','vibration_z',
            'temperature_bearing','temperature_motor',
            'rotation_speed_rpm','current_ampere',
            'oil_pressure_bar','load_percent']

X = df[features]
y = df['fault_label']
fault_names = ['Normal','Bearing_Fault','Imbalance','Misalignment','Tool_Wear']

# Normalise features to 0-1
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")

# Train Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Predict on test set — raw continuous output
y_pred_raw = lr_model.predict(X_test)

# Regression metrics (fault_label is treated as a numeric severity scale 0-4)
mse = mean_squared_error(y_test, y_pred_raw)
r2 = r2_score(y_test, y_pred_raw)
print(f"\nLinear Regression — Mean Squared Error: {mse:.4f}")
print(f"Linear Regression — R2 Score: {r2:.4f}")

# Linear Regression outputs continuous values, so round and clip to the
# nearest valid fault label to compare against the classifier models
y_pred = np.clip(np.round(y_pred_raw), 0, len(fault_names) - 1).astype(int)

accuracy = accuracy_score(y_test, y_pred) * 100
print(f"\nLinear Regression Accuracy (rounded to nearest class): {accuracy:.2f}%")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=fault_names, zero_division=0))

# Feature coefficients
coefficients = pd.Series(lr_model.coef_, index=features)
print("Feature Coefficients:")
print(coefficients.sort_values(key=abs, ascending=False).round(4))

# Confusion matrix and coefficient charts
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
            xticklabels=fault_names, yticklabels=fault_names,
            ax=axes[0], linewidths=0.5)
axes[0].set_title(f"Confusion Matrix — Accuracy: {accuracy:.2f}%")
axes[0].set_ylabel("Actual")
axes[0].set_xlabel("Predicted")
axes[0].set_xticklabels(fault_names, rotation=20, ha='right', fontsize=8)
axes[0].set_yticklabels(fault_names, rotation=0, fontsize=8)

coefficients_sorted = coefficients.reindex(coefficients.abs().sort_values(ascending=False).index)
colors = ['crimson' if c < 0 else 'steelblue' for c in coefficients_sorted.values]
axes[1].barh(coefficients_sorted.index, coefficients_sorted.values, color=colors)
axes[1].set_xlabel("Coefficient Value")
axes[1].set_title("Feature Coefficients — Linear Regression")
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig("linear_regression_results.png", dpi=150, bbox_inches='tight')
plt.close()
print("\nChart saved: linear_regression_results.png")
