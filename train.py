from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def train_model():
    # Load dataset
    iris = load_iris()
    X, y = iris.data, iris.target

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Evaluate
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, X_test
# train.py

import joblib
from model import train_model

model, accuracy, X_test = train_model()

# Save model artifact
joblib.dump(model, "model.joblib")

print(f"Model Accuracy: {accuracy:.4f}")
print("Model successfully saved!")
#test.py

from model import train_model


def test_model_accuracy():
    model, accuracy, X_test = train_model()
    assert accuracy >= 0.90


def test_model_prediction():
    model, accuracy, X_test = train_model()
    predictions = model.predict(X_test)
    assert len(predictions) == len(X_test)


def test_prediction_classes():
    model, accuracy, X_test = train_model()
    predictions = model.predict(X_test)
    assert all(p in [0, 1, 2] for p in predictions)