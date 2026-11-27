import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load preprocessed dataset
df = pd.read_csv("dataset/cleaned_sms.csv")
df = df.dropna(subset=["cleaned_message", "label"])

X = df["cleaned_message"].astype(str)
y = df["label"].astype(int)

print("Total messages:", len(df))
print("\nClass distribution:")
print(y.value_counts())

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Define three machine learning pipelines
models = {
    "Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", MultinomialNB())
    ]),

    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),

    "SVM": Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LinearSVC())
    ])
}

results = []
best_model = None
best_model_name = None
best_f1 = -1

# Train and evaluate each model
for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Ham", "Spam"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_model_name = name

# Display model comparison
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n--- MODEL COMPARISON ---")
print(results_df.to_string(index=False))

# Save comparison results
results_df.to_csv("results/model_comparison.csv", index=False)

# Save the best complete pipeline
joblib.dump(best_model, "models/best_spam_model.pkl")

# Save model name
with open("models/best_model_name.txt", "w") as file:
    file.write(best_model_name)

print("\nBest model:", best_model_name)
print("Best F1 score:", round(best_f1, 4))
print("\nBest model saved successfully!")
print("Location: models/best_spam_model.pkl")
