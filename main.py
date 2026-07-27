import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────
df = pd.read_csv("data.csv")

print("=" * 50)
print("LIFE EXPECTANCY ANALYSIS — DATA OVERVIEW")
print("=" * 50)
print(f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}\n")

# Detect the Life Expectancy column dynamically
life_col = [col for col in df.columns if "Life" in col][0]
print(f"Target column detected: '{life_col}'")

# ─────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────
print("\n--- Missing Values ---")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Drop rows with missing target values
df = df.dropna(subset=[life_col])

# Fill remaining numeric nulls with column mean
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

print(f"\nAfter cleaning: {df.shape[0]} rows remaining")

# ─────────────────────────────────────────────
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
print("\n--- Statistical Summary ---")
print(df[life_col].describe().round(2))

# Top 3 countries by average life expectancy
print("\n--- Top 3 Countries (Highest Avg Life Expectancy) ---")
top_countries = df.groupby("Country")[life_col].mean().nlargest(3)
print(top_countries.round(2))

# Bottom 3 countries
print("\n--- Bottom 3 Countries (Lowest Avg Life Expectancy) ---")
bottom_countries = df.groupby("Country")[life_col].mean().nsmallest(3)
print(bottom_countries.round(2))

# ─────────────────────────────────────────────
# 4. VISUALIZATIONS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Life Expectancy — Exploratory Data Analysis", fontsize=14, fontweight="bold")

# Histogram
axes[0].hist(df[life_col].dropna(), bins=25, color="#3b82f6", edgecolor="white", alpha=0.85)
axes[0].set_title("Distribution of Life Expectancy")
axes[0].set_xlabel("Life Expectancy (years)")
axes[0].set_ylabel("Frequency")
axes[0].axvline(df[life_col].mean(), color="red", linestyle="--", label=f"Mean: {df[life_col].mean():.1f}")
axes[0].legend()

# Correlation with numeric features
numeric_df = df.select_dtypes(include=[np.number])
correlations = numeric_df.corr()[life_col].drop(life_col).abs().nlargest(8)

axes[1].barh(correlations.index, correlations.values, color="#0d9488", edgecolor="white", alpha=0.85)
axes[1].set_title("Top Features Correlated with Life Expectancy")
axes[1].set_xlabel("Absolute Correlation")
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig("eda_output.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nEDA chart saved as 'eda_output.png'")

# ─────────────────────────────────────────────
# 5. FEATURE SELECTION & TRAIN/TEST SPLIT
# ─────────────────────────────────────────────
# Select top correlated numeric features
top_features = correlations.head(5).index.tolist()
print(f"\n--- Selected Features for Model ---\n{top_features}")

X = df[top_features]
y = df[life_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining set: {len(X_train)} samples")
print(f"Test set:     {len(X_test)} samples")

# ─────────────────────────────────────────────
# 6. MODEL TRAINING — LINEAR REGRESSION
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_scaled, y_train)
print("\n✅ Linear Regression model trained successfully.")

# ─────────────────────────────────────────────
# 7. MODEL EVALUATION
# ─────────────────────────────────────────────
y_pred = model.predict(X_test_scaled)

r2  = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\n" + "=" * 50)
print("MODEL EVALUATION RESULTS")
print("=" * 50)
print(f"  R² Score  : {r2:.4f}  (1.0 = perfect)")
print(f"  MAE       : {mae:.2f} years")
print(f"  MSE       : {mse:.2f}")
print(f"  RMSE      : {rmse:.2f} years")

# Feature coefficients
print("\n--- Feature Coefficients ---")
for feat, coef in zip(top_features, model.coef_):
    print(f"  {feat:<35} {coef:+.4f}")

# ─────────────────────────────────────────────
# 8. PREDICTION vs ACTUAL SCATTER PLOT
# ─────────────────────────────────────────────
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, alpha=0.6, color="#3b82f6", edgecolors="white", linewidths=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         "r--", linewidth=1.5, label="Perfect Prediction")
plt.xlabel("Actual Life Expectancy (years)")
plt.ylabel("Predicted Life Expectancy (years)")
plt.title(f"Actual vs Predicted — R² = {r2:.4f}")
plt.legend()
plt.tight_layout()
plt.savefig("prediction_output.png", dpi=150, bbox_inches="tight")
plt.show()
print("Prediction chart saved as 'prediction_output.png'")
