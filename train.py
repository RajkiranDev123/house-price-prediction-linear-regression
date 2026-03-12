# train_and_save_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import pickle

# -------------------- Load Dataset --------------------
data = pd.read_csv("./indian_housing.csv")  # Make sure CSV is in the same folder
print("First 5 rows:\n", data.head())

# -------------------- Encode Categorical Columns --------------------
categorical_cols = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
    "furnishingstatus",
]
data_encoded = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

# -------------------- Features and Target --------------------
X = data_encoded.drop("price", axis=1)
y = data_encoded["price"]

# -------------------- Train/Test Split --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------- Train Linear Regression --------------------
model = LinearRegression()
model.fit(X_train, y_train)
print("Model trained successfully!")

# -------------------- Evaluate --------------------
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# -------------------- Save Model --------------------
with open("linear_regression_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Model saved as 'linear_regression_model.pkl'")

# -------------------- Plot --------------------
plt.scatter(y_test, y_pred, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()