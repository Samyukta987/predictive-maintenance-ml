import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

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

# Train Random Forest
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10,
                                   min_samples_split=5, min_samples_leaf=2,
                                   random_state=42)
rf_model.fit(X_train, y_train)

# Predict on test set
y_pred = rf_model.predict(X_test)

# Results
accuracy = accuracy_score(y_test, y_pred) * 100
print(f"\nRandom Forest Accuracy: {accuracy:.2f}%")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=fault_names))

# Feature importance
importances = pd.Series(rf_model.feature_importances_, index=features)
print("Feature Importance:")
print(importances.sort_values(ascending=False).round(4))

# Confusion matrix and feature importance charts
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=fault_names, yticklabels=fault_names,
            ax=axes[0], linewidths=0.5)
axes[0].set_title(f"Confusion Matrix — Accuracy: {accuracy:.2f}%")
axes[0].set_ylabel("Actual")
axes[0].set_xlabel("Predicted")
axes[0].set_xticklabels(fault_names, rotation=20, ha='right', fontsize=8)
axes[0].set_yticklabels(fault_names, rotation=0, fontsize=8)

importances_sorted = importances.sort_values(ascending=False)
axes[1].barh(importances_sorted.index, importances_sorted.values, color='seagreen')
axes[1].set_xlabel("Importance Score")
axes[1].set_title("Feature Importance — Random Forest")
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig("random_forest_results.png", dpi=150, bbox_inches='tight')
plt.close()
print("\nChart saved: random_forest_results.png")
