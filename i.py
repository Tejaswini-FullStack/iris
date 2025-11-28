# ============================================
# IRIS CLASSIFICATION PROJECT - FULL CODE
# ============================================

# 1. IMPORT LIBRARIES
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 2. LOAD DATASET
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

print("\nDataset Head:")
print(df.head())

# 3. EDA (OPTIONAL VISUALIZATION)
sns.pairplot(df, hue="target")
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.show()

# 4. SPLIT DATA
X = df.iloc[:, :-1]   # features
y = df['target']      # labels

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. SCALING
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. TRAIN MODELS
lr = LogisticRegression()
dt = DecisionTreeClassifier()
rf = RandomForestClassifier()

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)

# 7. PREDICT
pred_lr = lr.predict(X_test)
pred_dt = dt.predict(X_test)
pred_rf = rf.predict(X_test)

# 8. ACCURACY
print("\nAccuracy Scores:")
print("Logistic Regression:", accuracy_score(y_test, pred_lr))
print("Decision Tree:", accuracy_score(y_test, pred_dt))
print("Random Forest:", accuracy_score(y_test, pred_rf))

# 9. BEST MODEL EVALUATION (Random Forest)
print("\nClassification Report (Random Forest):")
print(classification_report(y_test, pred_rf))

# Confusion Matrix
cm = confusion_matrix(y_test, pred_rf)
sns.heatmap(cm, annot=True, cmap="Blues")
plt.title("Confusion Matrix - Random Forest")
plt.show()

# 10. PREDICT NEW SAMPLE
sample = np.array([[5.1, 3.5, 1.4, 0.2]])
sample_scaled = scaler.transform(sample)
prediction = rf.predict(sample_scaled)

print("\nNew Sample Prediction:", prediction)
print("Predicted Species:", iris.target_names[prediction][0])
