
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
# Load dataset
df = pd.read_csv(
    "dataset/sales_data.csv",
    encoding="cp1252"
)

print("Original Dataset Shape:", df.shape)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Convert Order Date into datetime
df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    errors="coerce"
)

# Convert Sales into numeric
df["Sales"] = pd.to_numeric(
    df["Sales"],
    errors="coerce"
)

# Remove rows with missing important values
df = df.dropna(subset=["Order Date", "Sales"])

# Sort records by date
df = df.sort_values("Order Date")

# Save cleaned dataset
df.to_csv(
    "output/cleaned_sales.csv",
    index=False
)

print("\nData Cleaning Completed!")
print("Cleaned Dataset Shape:", df.shape)
print("\nCleaned Data Preview:")
print(df[["Order Date", "Sales"]].head())

print("\nCleaned dataset saved successfully!")

import matplotlib.pyplot as plt

# Monthly sales analysis
monthly_sales = (
    df.set_index("Order Date")["Sales"]
    .resample("MS")
    .sum()
)

# Display monthly sales
print("\nMonthly Sales:")
print(monthly_sales.head(12))

# Create sales trend graph
plt.figure(figsize=(12, 6))

plt.plot(
    monthly_sales.index,
    monthly_sales.values,
    marker="o",
    label="Monthly Sales"
)

plt.title("Historical Monthly Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.legend()
plt.grid(True)

plt.tight_layout()

# Save graph
plt.savefig("output/sales_trend.png")

plt.show()

print("\nSales Trend Graph Created Successfully!")

# STEP 14: Predictive Analytics Model

# Create month index
X = np.arange(len(monthly_sales)).reshape(-1, 1)

# Target variable
y = monthly_sales.values

# Split data chronologically
split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

print("\nLinear Regression Model Training Completed!")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))
print("Model Predictions:")
print(y_pred)

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION RESULTS")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# STEP 16: Actual vs Predicted Sales Graph

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))

plt.plot(
    np.arange(len(y_test)),
    y_test,
    marker="o",
    label="Actual Sales"
)

plt.plot(
    np.arange(len(y_pred)),
    y_pred,
    marker="o",
    label="Predicted Sales"
)

plt.title("Actual vs Predicted Monthly Sales")
plt.xlabel("Testing Month")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("output/actual_vs_predicted.png")

plt.show()

print("Actual vs Predicted Graph Created Successfully!")

# STEP 17: Future Sales Forecasting

# Generate next 6 month indexes
future_X = np.arange(
    len(monthly_sales),
    len(monthly_sales) + 6
).reshape(-1, 1)

# Predict future sales
future_sales = model.predict(future_X)

# Generate future dates
future_dates = pd.date_range(
    start=monthly_sales.index[-1] + pd.offsets.MonthBegin(1),
    periods=6,
    freq="MS"
)

# Create forecast dataframe
forecast = pd.DataFrame({
    "Date": future_dates,
    "Predicted Sales": future_sales
})

print("\nNEXT 6 MONTHS SALES FORECAST")
print(forecast)

# Save forecast
forecast.to_csv(
    "output/future_sales_forecast.csv",
    index=False
)

print("\nFuture Forecast Saved Successfully!")

# STEP 18: Future Forecast Visualization

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_sales.index,
    monthly_sales.values,
    label="Historical Sales"
)

plt.plot(
    future_dates,
    future_sales,
    marker="o",
    linestyle="--",
    label="Future Predicted Sales"
)

plt.title("Future Sales Forecast - Next 6 Months")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("output/future_forecast.png")

plt.show()

print("Future Forecast Graph Created Successfully!")
