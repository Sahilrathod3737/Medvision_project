import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data = pd.read_csv("dataset.csv")

# Convert categorical → numeric
data = pd.get_dummies(data)

# Target
target_column = "HeartDisease"

X = data.drop(target_column, axis=1)
y = data[target_column]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Save model + accuracy
joblib.dump(model, "model.pkl")
joblib.dump(accuracy, "accuracy.pkl")

print(f"✅ Model trained! Accuracy: {accuracy*100:.2f}%")