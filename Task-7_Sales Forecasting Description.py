import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import xgboost as xgb
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# ------ Data Loading & Merging ------
# Get current script directory
script_dir = os.path.dirname(os.path.abspath(__file__))

# Define data directory
data_dir = r"D:\Project Files\Python\Task-7_Sales Forecasting Description"

# Load datasets
try:
    train = pd.read_csv(os.path.join(data_dir, 'train.csv'), parse_dates=['Date'])
    stores = pd.read_csv(os.path.join(data_dir, 'stores.csv'))
    features = pd.read_csv(os.path.join(data_dir, 'features.csv'), parse_dates=['Date'])
except FileNotFoundError as e:
    print(f"Error loading files: {e}")
    print("Please ensure these files exist in the directory:")
    print(f"- {data_dir}\\train.csv")
    print(f"- {data_dir}\\stores.csv")
    print(f"- {data_dir}\\features.csv")
    exit(1)

# Merge datasets
data = train.merge(stores, on='Store', how='left')
data = data.merge(features, on=['Store', 'Date'], how='left')

# Sort data chronologically
data = data.sort_values(['Store', 'Dept', 'Date'])

# ------ Data Preprocessing ------
# Handle missing values
markdown_cols = ['MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5']
for col in markdown_cols:
    data[col] = data[col].fillna(0)

data['CPI'] = data['CPI'].fillna(data['CPI'].mean())
data['Unemployment'] = data['Unemployment'].fillna(data['Unemployment'].mean())

# Convert IsHoliday to numeric
data['IsHoliday'] = data['IsHoliday_y'].astype(int)  # Use the version from features

# ------ Feature Engineering ------
# Time-based features
data['Year'] = data['Date'].dt.year
data['Month'] = data['Date'].dt.month
data['Week'] = data['Date'].dt.isocalendar().week
data['DayOfWeek'] = data['Date'].dt.dayofweek
data['DayOfYear'] = data['Date'].dt.dayofyear

# Holiday features
holiday_weeks = data[data['IsHoliday'] == 1]['Week'].unique()
data['Holiday_Week'] = data['Week'].apply(lambda x: 1 if x in holiday_weeks else 0)

# Lag features (past sales)
for lag in [1, 2, 3, 4, 52]:
    data[f'lag_{lag}'] = data.groupby(['Store', 'Dept'])['Weekly_Sales'].shift(lag)

# Rolling statistics
data['rolling_avg_4'] = data.groupby(['Store', 'Dept'])['Weekly_Sales'].transform(
    lambda x: x.rolling(window=4, min_periods=1).mean())
data['rolling_std_8'] = data.groupby(['Store', 'Dept'])['Weekly_Sales'].transform(
    lambda x: x.rolling(window=8, min_periods=1).std())

# Fill remaining missing values
data.fillna(0, inplace=True)

# ------ Time-Aware Validation Split ------
cutoff_date = data['Date'].max() - pd.DateOffset(weeks=12)
train_data = data[data['Date'] <= cutoff_date]
test_data = data[data['Date'] > cutoff_date]

# Features and target
features = ['Store', 'Dept', 'Size', 'Year', 'Month', 'Week', 'DayOfWeek', 
            'lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_52',
            'rolling_avg_4', 'rolling_std_8', 'IsHoliday',
            'Temperature', 'Fuel_Price', 'CPI', 'Unemployment',
            'MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5']

X_train = train_data[features]
y_train = train_data['Weekly_Sales']
X_test = test_data[features]
y_test = test_data['Weekly_Sales']

# ------ Model Training (XGBoost) ------
# Time-series cross-validation
tscv = TimeSeriesSplit(n_splits=3)
model = xgb.XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='rmse'  # Moved eval_metric here
)

print("Training model with cross-validation...")
for fold, (train_index, val_index) in enumerate(tscv.split(X_train)):
    print(f"\nFold {fold+1}:")
    X_fold_train, X_fold_val = X_train.iloc[train_index], X_train.iloc[val_index]
    y_fold_train, y_fold_val = y_train.iloc[train_index], y_train.iloc[val_index]
    
    model.fit(
        X_fold_train, 
        y_fold_train,
        eval_set=[(X_fold_val, y_fold_val)],
        verbose=50
    )

# Final model training
print("\nTraining final model...")
model.fit(X_train, y_train)

# ------ Prediction & Evaluation ------
print("\nGenerating predictions...")
test_data['Predicted'] = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, test_data['Predicted']))
mae = mean_squared_error(y_test, test_data['Predicted'])
print(f"Test RMSE: {rmse:.2f}")
print(f"Test MAE: {mae:.2f}")

# ------ Plotting Results ------
print("\nGenerating visualizations...")
plt.figure(figsize=(15, 8))

# Aggregate weekly sales
agg_df = test_data.groupby('Date')[['Weekly_Sales', 'Predicted']].sum()

# Plot results
plt.plot(agg_df.index, agg_df['Weekly_Sales'], label='Actual Sales', marker='o', linewidth=2)
plt.plot(agg_df.index, agg_df['Predicted'], label='Predicted Sales', linestyle='--', linewidth=2)
plt.title(f'Walmart Sales Forecast (RMSE: {rmse:.2f})', fontsize=16)
plt.xlabel('Date', fontsize=14)
plt.ylabel('Weekly Sales ($)', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'forecast_plot.png'))
print("Saved forecast_plot.png")

# Feature Importance
plt.figure(figsize=(12, 8))
feat_importances = pd.Series(model.feature_importances_, index=features)
feat_importances.nlargest(15).sort_values().plot(kind='barh', color='skyblue')
plt.title('Top 15 Feature Importances', fontsize=16)
plt.xlabel('Importance Score', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'feature_importance.png'))
print("Saved feature_importance.png")

# Actual vs Predicted Scatter Plot
plt.figure(figsize=(10, 8))
plt.scatter(y_test, test_data['Predicted'], alpha=0.5, color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Actual vs Predicted Sales', fontsize=16)
plt.xlabel('Actual Sales ($)', fontsize=12)
plt.ylabel('Predicted Sales ($)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'actual_vs_predicted.png'))
print("Saved actual_vs_predicted.png")

# Show all plots
plt.show()

print("\nForecasting completed successfully!")