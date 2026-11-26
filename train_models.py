import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Load dataset
df = pd.read_csv("ADSI_Table_1A.2_2_cleaned.csv")

# Select 53 cities
cities_df = df.iloc[39:92].copy()

# Select required columns
columns = ["Road_Cases", "Road_Injured", "Road_Died"]

for col in columns:
    cities_df[col] = pd.to_numeric(
        cities_df[col], errors="coerce"
    )

cities_df = cities_df.dropna(subset=columns)

# Input features
X = cities_df[["Road_Cases", "Road_Injured"]]

# Target variable
y = cities_df["Road_Died"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Random Forest Model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

# Linear Regression Model
lr_model = LinearRegression()

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

# Compare model performance
results = pd.DataFrame({
    "Model": ["Random Forest", "Linear Regression"],
    "MAE": [
        mean_absolute_error(y_test, rf_pred),
        mean_absolute_error(y_test, lr_pred)
    ],
    "RMSE": [
        np.sqrt(mean_squared_error(y_test, rf_pred)),
        np.sqrt(mean_squared_error(y_test, lr_pred))
    ],
    "R2 Score": [
        r2_score(y_test, rf_pred),
        r2_score(y_test, lr_pred)
    ]
})

print("\nMODEL COMPARISON RESULTS")
print(results.round(3))