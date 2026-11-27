## Implementation of SGD Classifier for Iris Species Prediction

### AIM

To write and verify a Python program using `SGDClassifier` to predict the species of an Iris flower (*setosa*, *versicolor*, or *virginica*) based on its morphological measurements.

### Equipments Required

* **Hardware:** PC / Laptop
* **Software:** Anaconda / Python 3.7+ Installation, Jupyter Notebook (with `numpy`, `matplotlib`, and `scikit-learn`)
* <img width="1365" height="2048" alt="image" src="https://github.com/user-attachments/assets/cdcc558a-6dc3-4e4f-8579-15596072ced9" />


---

### Algorithm

1. Load the Iris dataset containing four features ($X$): sepal length, sepal width, petal length, and petal width, along with three target classes ($y$): `setosa`, `versicolor`, and `virginica`.
2. Split the dataset into training and testing sets using `train_test_split` (preserving class proportions with `stratify=y`).
3. Standardize the features using `StandardScaler` so each measurement has zero mean and unit variance, which helps stochastic gradient descent converge smoothly.
4. Initialize `SGDClassifier` (for example, with `loss="log_loss"` for probabilistic linear classification or `loss="hinge"` for linear SVM-style margins) and fit it on the scaled training data. Under a one-vs.-rest scheme, the model learns weight vectors $w_k$ and biases $b_k$ for each class $k$:

$$z_k = w_k^T x + b_k$$


5. Predict species labels on the test set and for a new flower sample, then evaluate model accuracy, confusion matrix, and classification metrics.
6. Visualize the predicted vs. actual test classifications and feature scatter relationships.

---

### Program

```python
"""
Program to implement the prediction of iris species using SGD Classifier.
Developed by: NANDHITHA S
RegisterNumber: 212224220069
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load the Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names
feature_names = iris.feature_names

# 2. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Standardize features for SGDClassifier
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Initialize and train SGDClassifier
clf = SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3, random_state=42)
clf.fit(X_train_scaled, y_train)

# 5. Predict on test set and on a new sample [sepal_len, sepal_wid, petal_len, petal_wid]
y_pred = clf.predict(X_test_scaled)

new_sample = np.array([[5.1, 3.5, 1.4, 0.2]])
new_sample_scaled = scaler.transform(new_sample)
new_pred_idx = clf.predict(new_sample_scaled)[0]
new_pred_probs = clf.predict_proba(new_sample_scaled)[0]

# 6. Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"Test Accuracy: {accuracy * 100:.2f}%")
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=target_names))
print(f"New Sample {new_sample[0]} -> Predicted Species: {target_names[new_pred_idx]}")
for name, prob in zip(target_names, new_pred_probs):
    print(f"  Probability ({name}): {prob:.4f}")

# 7. Visualize Petal Length vs Petal Width on the test set
plt.figure(figsize=(8, 5))
colors = ["red", "green", "blue"]
for idx, species in enumerate(target_names):
    mask = y_test == idx
    plt.scatter(X_test[mask, 2], X_test[mask, 3], color=colors[idx], label=f"Actual: {species}", s=70)

misclassified = y_test != y_pred
if np.any(misclassified):
    plt.scatter(
        X_test[misclassified, 2],
        X_test[misclassified, 3],
        facecolors="none",
        edgecolors="black",
        s=160,
        linewidths=2,
        label="Misclassified",
    )

plt.title("SGDClassifier on Iris Test Set (Petal Measurements)")
plt.xlabel(feature_names[2])
plt.ylabel(feature_names[3])
plt.legend()
plt.grid(True)
plt.show()

```

---

### Output

```text
Test Accuracy: 96.67%

Confusion Matrix:
 [[10  0  0]
  [ 0  9  1]
  [ 0  0 10]]

Classification Report:
               precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       1.00      0.90      0.95        10
   virginica       0.91      1.00      0.95        10

    accuracy                           0.97        30
   macro avg       0.97      0.97      0.97        30
weighted avg       0.97      0.97      0.97        30

New Sample [5.1 3.5 1.4 0.2] -> Predicted Species: setosa
  Probability (setosa): 0.9968
  Probability (versicolor): 0.0032
  Probability (virginica): 0.0000

```

---

### Result

Thus, the program to implement the prediction of the Iris species using `SGDClassifier` was written and verified using Python programming.
