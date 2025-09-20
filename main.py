import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Generate synthetic wine quality data
np.random.seed(42)
n_samples = 100
data = {
    'fixed acidity': np.random.uniform(4, 16, n_samples),
    'volatile acidity': np.random.uniform(0.1, 1.5, n_samples),
    'citric acid': np.random.uniform(0, 1, n_samples),
    'residual sugar': np.random.uniform(1, 15, n_samples),
    'chlorides': np.random.uniform(0.01, 0.6, n_samples),
    'free sulfur dioxide': np.random.uniform(1, 70, n_samples),
    'total sulfur dioxide': np.random.uniform(6, 290, n_samples),
    'density': np.random.uniform(0.98, 1.01, n_samples),
    'pH': np.random.uniform(2.7, 4, n_samples),
    'sulphates': np.random.uniform(0.3, 1.5, n_samples),
    'alcohol': np.random.uniform(8, 15, n_samples),
    'quality': np.random.randint(3, 9, n_samples)  # Wine quality scores (3-8)
}

df = pd.DataFrame(data)

# Define features (X) and target variable (y)
X = df.drop('quality', axis=1)
y = df['quality']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a Random Forest Classifier model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

# Print classification report
print(classification_report(y_test, y_pred, zero_division=0))