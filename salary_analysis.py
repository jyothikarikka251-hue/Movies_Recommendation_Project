# salary_prediction.py

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load Dataset
df = pd.read_csv("Salary_dataset.csv")

print("=" * 50)
print("SALARY PREDICTION MODEL")
print("=" * 50)

print("\nDataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# Features and Target
X = df[['YearsExperience']]
y = df['Salary']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create and Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions on Test Data
y_pred = model.predict(X_test)

# Evaluation Metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("-" * 30)
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.4f}")

# Model Parameters
print("\nModel Parameters")
print("-" * 30)
print(f"Intercept: {model.intercept_:.2f}")
print(f"Coefficient: {model.coef_[0]:.2f}")

# User Prediction
experience = float(input("\nEnter Years of Experience: "))

# Create DataFrame with same column name as training data
experience_df = pd.DataFrame({
    'YearsExperience': [experience]
})

predicted_salary = model.predict(experience_df)

print(f"\nPredicted Salary: ₹{predicted_salary[0]:,.2f}")

# Visualization
plt.figure(figsize=(8, 5))

plt.scatter(
    X['YearsExperience'],
    y,
    label="Actual Data"
)

plt.plot(
    X['YearsExperience'],
    model.predict(X),
    linewidth=2,
    label="Regression Line"
)

plt.title("Salary Prediction using Linear Regression")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.legend()
plt.grid(True)

plt.show()