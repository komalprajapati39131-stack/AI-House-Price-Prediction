import math
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV


# --- 1. DATA EXPLORATION ---
df = pd.read_csv("train.csv")

print("First 5 Rows")
print(df.head())

print("\nLast 5 Rows")
print(df.tail())

print("\nShape")
print(df.shape)

print("\nColumns")
print(df.columns)

print("\nInformation")
print(df.info())

print("\nStatistics")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

print("\nTotal Missing Values")
print(df.isnull().sum().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

print("\nData Types")
print(df.dtypes)

numerical = df.select_dtypes(include=["int64", "float64"])
print("\nNumerical Columns")
print(numerical.columns)

categorical = df.select_dtypes(include=["object"])
print("\nCategorical Columns")
print(categorical.columns)

# --- 2. VISUALIZATION ---
plt.figure(figsize=(8, 5))
plt.hist(df["SalePrice"], bins=30)
plt.title("Sale Price Distribution")
plt.xlabel("Sale Price")
plt.ylabel("Number of Houses")
plt.show()

plt.figure(figsize=(8, 5))
plt.scatter(df["GrLivArea"], df["SalePrice"])
plt.xlabel("Living Area")
plt.ylabel("Sale Price")
plt.title("Living Area vs Sale Price")
plt.show()

plt.figure(figsize=(8, 5))
plt.scatter(df["OverallQual"], df["SalePrice"])
plt.title("Overall Quality vs Sale Price")
plt.xlabel("Overall Quality")
plt.ylabel("Sale Price")
plt.show()

plt.figure(figsize=(8, 5))
plt.boxplot(df["SalePrice"])
plt.title("Sale Price Boxplot")
plt.show()

# --- 3. CORRELATION ANALYSIS ---
correlation = df.select_dtypes(include=["int64", "float64"]).corr()
print(correlation)

print("\nCorrelation with SalePrice")
print(correlation["SalePrice"].sort_values(ascending=False))

plt.figure(figsize=(15, 10))
sns.heatmap(correlation, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# --- 4. HANDLING MISSING VALUES ---
missing = df.isnull().sum()
print(missing[missing > 0])

df["LotFrontage"] = df["LotFrontage"].fillna(df["LotFrontage"].mean())
df["MasVnrArea"] = df["MasVnrArea"].fillna(df["MasVnrArea"].mean())
df["GarageYrBlt"] = df["GarageYrBlt"].fillna(df["GarageYrBlt"].mean())
df["Alley"] = df["Alley"].fillna(df["Alley"].mode()[0])
df["MasVnrType"] = df["MasVnrType"].fillna(df["MasVnrType"].mode()[0])
df["BsmtQual"] = df["BsmtQual"].fillna(df["BsmtQual"].mode()[0])
df["Electrical"] = df["Electrical"].fillna(df["Electrical"].mode()[0])

# --- 5. CATEGORICAL ENCODING ---
encoder = LabelEncoder()
df["Street"] = encoder.fit_transform(df["Street"])
df["CentralAir"] = encoder.fit_transform(df["CentralAir"])

print(df[["Street", "CentralAir"]].head())

categorical = df.select_dtypes(include=["object"])
print(categorical.columns)

# FIXED: Standardized the loop to fit and transform safely on the data
for column in categorical.columns:
    df[column] = encoder.fit_transform(df[column].astype(str))

print(df.dtypes)

# --- 6. SPLITTING DATA ---
X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)

# --- 7. MODEL TRAINING & PREDICTION ---
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Actual Prices")
print(y_test.values)

print("\nPredicted Prices")
print(y_pred)

# --- 8. EVALUATION ---
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = math.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# --- 9. SAVE & TEST INFERENCE ---
joblib.dump(model, "house_price_model.pkl")
print("\nModel Saved Successfully!")

new_house = X.iloc[[0]]
prediction = model.predict(new_house)
print("Predicted Price:", prediction)

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("Random Forest R2 Score:", r2_score(y_test, rf_pred))
print("Random Forest MAE:", mean_absolute_error(y_test, rf_pred))

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = math.sqrt(rf_mse)
rf_r2 = r2_score(y_test, rf_pred)

print("\nRandom Forest Results")
print("MAE :", rf_mae)
print("MSE :", rf_mse)
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)

print("\n========== Model Comparison ==========")

print("Linear Regression R2 :", r2)
print("Random Forest R2     :", rf_r2)

if rf_r2 > r2:
    print("✅ Random Forest performed better.")
else:
    print("✅ Linear Regression performed better.")

joblib.dump(rf_model, "house_price_random_forest.pkl")

print("Random Forest Model Saved Successfully!")


importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance)
print(feature_importance.head(10))


top10 = feature_importance.head(10)

plt.figure(figsize=(10,6))

plt.bar(top10["Feature"], top10["Importance"])

plt.xticks(rotation=45)

plt.xlabel("Features")
plt.ylabel("Importance")

plt.title("Top 10 Important Features")

plt.show()


param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5]
}

grid = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid.fit(X_train, y_train)

print("Best Parameters:")
print(grid.best_params_)

best_model = grid.best_estimator_

best_pred = best_model.predict(X_test)

print("Best Model R2 Score:", r2_score(y_test, best_pred))