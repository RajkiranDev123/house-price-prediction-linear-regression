# predict_new_house.py
import pandas as pd
import pickle

# -------------------- Load the trained model --------------------
with open("linear_regression_model.pkl", "rb") as f:
    model = pickle.load(f)

# -------------------- Enter New House Details --------------------
# Make sure to match all features from training data
new_house = {
    "area": 8500,
    "bedrooms": 3,
    "bathrooms": 2,
    "stories": 2,
    "parking": 2,
    "mainroad_yes": 1,
    "guestroom_yes": 0,
    "basement_yes": 0,
    "hotwaterheating_yes": 0,
    "airconditioning_yes": 1,
    "prefarea_yes": 1,
    "furnishingstatus_semi-furnished": 0,
    "furnishingstatus_unfurnished": 1
}

# Convert to DataFrame
new_house_df = pd.DataFrame([new_house])

# -------------------- Predict Price --------------------
predicted_price = model.predict(new_house_df)
print(f"Predicted House Price: {predicted_price[0]:,.2f}")