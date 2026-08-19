import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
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

# Normalise features to 0-1 — important for KNN since it is distance-based
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")

# Find the best k using 5-fold cross-validation on the TRAINING set only —
# the test set is never touched during k selection, so the final test
# accuracy is not inflated by tuning on it
k_range = range(1, 21)
k_scores = []
for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    cv_scores = cross_val_score(knn, X_train, y_train, cv=5)
    k_scores.append(cv_scores.mean())

best_k = k_range[int(np.argmax(k_scores))]
print(f"\nBest k value: {best_k} (Cross-Validation Accuracy: {max(k_scores)*100:.2f}%)")

# Train KNN with the best k
knn_model = KNeighborsClassifier(n_neighbors=best_k)
knn_model.fit(X_train, y_train)

# Predict on test set
y_pred = knn_model.predict(X_test)

# Results
accuracy = accuracy_score(y_test, y_pred) * 100
print(f"\nKNN Accuracy: {accuracy:.2f}%")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=fault_names))

# Confusion matrix and k-selection charts
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
            xticklabels=fault_names, yticklabels=fault_names,
            ax=axes[0], linewidths=0.5)
axes[0].set_title(f"Confusion Matrix — Accuracy: {accuracy:.2f}%")
axes[0].set_ylabel("Actual")
axes[0].set_xlabel("Predicted")
axes[0].set_xticklabels(fault_names, rotation=20, ha='right', fontsize=8)
axes[0].set_yticklabels(fault_names, rotation=0, fontsize=8)

axes[1].plot(list(k_range), [s*100 for s in k_scores], marker='o', color='purple')
axes[1].axvline(best_k, color='red', linestyle='--', alpha=0.6, label=f'Best k = {best_k}')
axes[1].set_xlabel("Number of Neighbors (k)")
axes[1].set_ylabel("Cross-Validation Accuracy (%)")
axes[1].set_title("KNN Cross-Validation Accuracy vs k")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("knn_results.png", dpi=150, bbox_inches='tight')
plt.close()
print("\nChart saved: knn_results.png")
