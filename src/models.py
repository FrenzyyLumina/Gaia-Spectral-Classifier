import numpy as np
import pandas as pd
import optuna
import matplotlib.pyplot as plt
import lime
import random
from lime import lime_tabular
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder



data_GaDR3 = pd.read_csv('data/dataGaia.csv')

target = "SpType-ELS"

excluded = {
    "Unnamed: 0", "Source", "Teff", "Dist", "Rad", "Lum-Flame",
    "Mass-Flame", "Age-Flame", "z-Flame", "pscol", "GRVSmag", "e_GRVSmag"
}

features = [col for col in data_GaDR3.columns if col not in excluded and col != target]
subset = data_GaDR3[features + [target]].dropna()

print("Raw rows:", len(data_GaDR3))
print("Rows after dropna:", len(subset))
print("Class counts:\n", subset[target].value_counts())
print(subset[features].describe().T[["min", "50%", "max", "mean", "std"]].round(3))


X = subset[features]
y = subset[target]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print("Split sizes:", len(X_train), len(X_val), len(X_test))
print("Training classes:\n", y_train.value_counts())

#Print the sizes of the splits and the class distributions
print("Training size:", len(X_train))
print("Validation size:", len(X_val))
print("Test size:", len(X_test))

print("Training classes:\n", y_train.value_counts())
print("Validation classes:\n", y_val.value_counts())
print("Test classes:\n", y_test.value_counts())

#Prints a summary of the class distributions in the training, validation, and test sets
summary = pd.DataFrame({
    'Train Count': y_train.value_counts(),
    'Train %': (y_train.value_counts(normalize=True) * 100).round(2),
    'Val Count': y_val.value_counts(),
    'Val %': (y_val.value_counts(normalize=True) * 100).round(2),
    'Test Count': y_test.value_counts(),
    'Test %': (y_test.value_counts(normalize=True) * 100).round(2)
})

print(summary)

# EDA
subset[target].value_counts().plot(kind="bar", figsize=(6, 3), title="Spectral Class Counts")
plt.xlabel("Spectral Class")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# Decision Tree Classifier
tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)
tree_predict = tree.predict(X_test)
tree_accuracy = accuracy_score(y_test, tree_predict)
tree_cm = confusion_matrix(y_test, tree_predict)

print("Decision Tree Accuracy:", tree_accuracy)

plt.figure(figsize=(8, 6))
plt.imshow(tree_cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Decision Tree Confusion Matrix")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# GaussianNB
grid = [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-5, 1e-3]
results = []
for var_smoothing in grid:
    classifier = GaussianNB(var_smoothing=var_smoothing).fit(X_train, y_train)
    results.append({
        "var_smoothing": var_smoothing,
        "train_accuracy": classifier.score(X_train, y_train),
        "val_accuracy": classifier.score(X_val, y_val),
    })

GaussianNB_DataFrame = pd.DataFrame(results)
top5_GaussianNB = GaussianNB_DataFrame.sort_values(by="val_accuracy", ascending=False).head(5)
best_var_smoothing = top5_GaussianNB.iloc[0]["var_smoothing"]
best_GaussianNB = GaussianNB(var_smoothing=best_var_smoothing).fit(X_train, y_train)
print(top5_GaussianNB.round(4).to_string(index=False))
print("Best var_smoothing:", best_var_smoothing)

plt.figure(figsize=(6, 3))
plt.semilogx(GaussianNB_DataFrame["var_smoothing"], GaussianNB_DataFrame["train_accuracy"], marker="o", label="Train")
plt.semilogx(GaussianNB_DataFrame["var_smoothing"], GaussianNB_DataFrame["val_accuracy"], marker="s", label="Validation")
plt.title("GaussianNB Accuracy vs Validation Accuracy")
plt.xlabel("Variance Smoothing")
plt.ylabel("Accuracy")
plt.legend()
plt.show()