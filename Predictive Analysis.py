
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

df = pd.read_csv("MA2020_ANDHRA_PRADESH.csv", encoding="latin1")
print("Initial Shape:", df.shape)

# Missing values BEFORE
print("\nMissing values BEFORE handling:")
missing_before = df.isnull().sum()
print(missing_before[missing_before > 0])

# Handle missing values
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = df.select_dtypes(include=['object']).columns

df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Missing values AFTER
print("\nMissing values AFTER handling:")
missing_after = df.isnull().sum()
print(missing_after[missing_after > 0])

# Standardize column names 
df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")

# Identify target column
target_col = [c for c in df.columns if 'internet' in c][0]
print("\nTarget column identified as:", target_col)

# Target distribution visualization (EDA)
print("\nTarget distribution:")
print(df[target_col].value_counts())

df[target_col].value_counts().plot(kind='bar')
plt.title("Distribution of Internet Facility Availability")
plt.xlabel("Internet Facility Category")
plt.ylabel("Number of Villages")
plt.show()

print("\nEDA completed. Dataset ready for modeling.\n")


# MODEL TRAINING & EVALUATION
# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])

# Features and target
X = df.drop(columns=[target_col])
y = df[target_col]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

final_accuracies = {}

# Function to print metrics in %
def print_metrics(model_name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred) * 100
    prec = precision_score(y_true, y_pred, average='weighted') * 100
    rec = recall_score(y_true, y_pred, average='weighted') * 100
    f1 = f1_score(y_true, y_pred, average='weighted') * 100

    print(f"\n===== {model_name} =====")
    print(f"Accuracy  : {acc:.2f}%")
    print(f"Precision : {prec:.2f}%")
    print(f"Recall    : {rec:.2f}%")
    print(f"F1-score  : {f1:.2f}%")
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

    final_accuracies[model_name] = acc

# Logistic Regression
lr = LogisticRegression(max_iter=2000)
lr.fit(X_train_scaled, y_train)
pred_lr = lr.predict(X_test_scaled)
print_metrics("Logistic Regression", y_test, pred_lr)

# Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
pred_dt = dt.predict(X_test)
print_metrics("Decision Tree", y_test, pred_dt)

# Support Vector Machine
svm = SVC(kernel='rbf')
svm.fit(X_train_scaled, y_train)
pred_svm = svm.predict(X_test_scaled)
print_metrics("Support Vector Machine", y_test, pred_svm)

# K-Nearest Neighbors
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
pred_knn = knn.predict(X_test_scaled)
print_metrics("K-Nearest Neighbors", y_test, pred_knn)

# BEST MODEL IDENTIFICATION
best_model = max(final_accuracies, key=final_accuracies.get)
best_accuracy = final_accuracies[best_model]

print("\n==============================")
print("BEST PERFORMING MODEL")
print("==============================")
print(f"Model    : {best_model}")
print(f"Accuracy : {best_accuracy:.2f}%")

# ACCURACY COMPARISON VISUAL
plt.figure(figsize=(7,4))
plt.bar(final_accuracies.keys(), final_accuracies.values())
plt.title("Accuracy Comparison of All Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=20)
plt.show()
