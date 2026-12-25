"""Train the Iris classifier, print its metrics and save it to model.joblib."""
import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# 1. Load the data (it comes with scikit-learn, so there is nothing to download)
data = load_iris()
X, y = data.data, data.target

# 2. Keep 20% of the flowers aside to test the model on data it has not seen
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 4. Check how good it is
pred = model.predict(X_test)
print("Test accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred, target_names=data.target_names))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

# 5. Save the model, with the value ranges seen in training (used by the app)
joblib.dump(
    {
        "model": model,
        "class_names": list(data.target_names),
        "min": X.min(axis=0).tolist(),
        "max": X.max(axis=0).tolist(),
    },
    "model.joblib",
)
print("Saved model.joblib")
