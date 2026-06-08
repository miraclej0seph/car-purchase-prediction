import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

# -----------------------------
# Load the dataset
# -----------------------------
df = pd.read_excel("Car_Purchasing_Data.xlsx")   # FIXED PATH


# -----------------------------
# Explore the dataset
# -----------------------------
print("\n--- FIRST FIVE ROWS ---")
print(df.head())
print("\n--- SHAPE (ROWS, COLUMNS) ---")
print(df.shape)
print("\n--- COLUMN NAMES ---")
print(df.columns)
print("\n--- DATA TYPES ---")
print(df.info())
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())
print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())
print("\n--- NUMERICAL COLUMNS ---")
print(df.select_dtypes(include=['int64', 'float64']).columns)
print("\n--- TEXT / OBJECT COLUMNS ---")
print(df.select_dtypes(include=['object']).columns)


# ---------------------------------------------
# PRIVACY, CONFIDENTIALITY & DATA CLEANING
# ---------------------------------------------
personal_info_cols = ["Customer Name", "Customer e-mail"]

print("\n--- REMOVING PERSONAL INFORMATION COLUMNS FOR PRIVACY ---")
df_cleaned = df.drop(columns=personal_info_cols)

# REMOVE COUNTRY (string column causing heatmap crash)
df_cleaned = df_cleaned.drop(columns=["Country"])

print("\n--- COLUMNS AFTER CLEANING ---")
print(df_cleaned.columns)


# ---------------------------------------------
# FEATURE AND TARGET SELECTION
# ---------------------------------------------
X = df_cleaned[["Gender", "Age", "Annual Salary", "Credit Card Debt", "Net Worth"]]
y = df_cleaned["Car Purchase Amount"]

print("\n--- SELECTED FEATURES (X) ---")
print(X.head())

print("\n--- TARGET VARIABLE (y) ---")
print(y.head())


# ---------------------------------------------
# DATA CLEANING AND PREPARATION
# ---------------------------------------------
print("\n--- MISSING VALUES CHECK ---")
print(df_cleaned.isnull().sum())

print("\n--- DUPLICATE ROWS CHECK ---")
duplicates = df_cleaned.duplicated().sum()
print("Number of duplicate rows:", duplicates)

if duplicates > 0:
    df_cleaned = df_cleaned.drop_duplicates()
    print("Duplicates removed.")

print("\n--- SUMMARY STATISTICS ---")
print(df_cleaned.describe())


# ---------------------------------------------
# SPLIT THE DATASET
# ---------------------------------------------
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n--- TRAINING SET SHAPE ---")
print(X_train.shape, y_train.shape)

print("\n--- TESTING SET SHAPE ---")
print(X_test.shape, y_test.shape)


# ------------------
# FEATURE SCALING 
# ------------------
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
scaler.fit(X_train)

# Keep DataFrame structure so feature names are preserved
X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=X.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

# --------------
# TRAIN MODELS 
# --------------
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

model_lr = LinearRegression()
model_dt = DecisionTreeRegressor(random_state=42)
model_rf = RandomForestRegressor(random_state=42)
model_svr = SVR()
model_knn = KNeighborsRegressor()

model_lr.fit(X_train_scaled, y_train)
model_dt.fit(X_train_scaled, y_train)
model_rf.fit(X_train_scaled, y_train)
model_svr.fit(X_train_scaled, y_train)
model_knn.fit(X_train_scaled, y_train)


# ---------------------------------------------
# EVALUATE MODELS
# ---------------------------------------------
def evaluate_model(y_test, y_pred):
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    return mae, rmse, r2

y_pred_lr = model_lr.predict(X_test_scaled)
y_pred_dt = model_dt.predict(X_test_scaled)
y_pred_rf = model_rf.predict(X_test_scaled)
y_pred_svr = model_svr.predict(X_test_scaled)
y_pred_knn = model_knn.predict(X_test_scaled)

results = {
    "Linear Regression": evaluate_model(y_test, y_pred_lr),
    "Decision Tree": evaluate_model(y_test, y_pred_dt),
    "Random Forest": evaluate_model(y_test, y_pred_rf),
    "Support Vector Regressor": evaluate_model(y_test, y_pred_svr),
    "KNN Regressor": evaluate_model(y_test, y_pred_knn)
}

print("\n--- MODEL PERFORMANCE RESULTS ---")
for model, (mae, rmse, r2) in results.items():
    print(f"{model}: MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.4f}")


# ---------------------------------------------
# SAVE BEST MODEL
# ---------------------------------------------
best_model = model_rf

joblib.dump(best_model, "models/best_car_purchase_model.pkl")
joblib.dump(scaler, "models/car_purchase_scaler.pkl")

print("\n--- MODEL AND SCALER SAVED SUCCESSFULLY ---")


# ---------------------------------------------
# VISUALISATIONS
# ---------------------------------------------

# 1. Correlation Heatmap (FIXED)
plt.figure(figsize=(10, 6))
sns.heatmap(df_cleaned.corr(), annot=True, cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap — Numeric Features")
plt.show()

# 2. Actual vs Predicted
y_pred_best = model_rf.predict(X_test_scaled)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_best, alpha=0.6, color="purple")
plt.xlabel("Actual Car Purchase Amount")
plt.ylabel("Predicted Car Purchase Amount")
plt.title("Actual vs Predicted Values (Random Forest)")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red")
plt.show()

# 3. Model Comparison Charts
models = list(results.keys())
mae_values = [results[m][0] for m in models]
rmse_values = [results[m][1] for m in models]
r2_values = [results[m][2] for m in models]

plt.figure(figsize=(10,5))
plt.bar(models, mae_values, color='skyblue')
plt.title("Model Comparison — MAE")
plt.ylabel("MAE (Lower is better)")
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(10,5))
plt.bar(models, rmse_values, color='lightgreen')
plt.title("Model Comparison — RMSE")
plt.ylabel("RMSE (Lower is better)")
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(10,5))
plt.bar(models, r2_values, color='salmon')
plt.title("Model Comparison — R² Score")
plt.ylabel("R² (Higher is better)")
plt.xticks(rotation=45)
plt.show()

# 4. Distribution
plt.figure(figsize=(10, 5))
sns.histplot(df_cleaned["Car Purchase Amount"], kde=True, color="blue")
plt.title("Distribution of Car Purchase Amount")
plt.xlabel("Car Purchase Amount")
plt.ylabel("Frequency")
plt.show()

# 5. Feature Importance
importances = model_rf.feature_importances_
feature_names = X.columns

plt.figure(figsize=(8, 5))
plt.barh(feature_names, importances, color="teal")
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.show()
