# Implementation of Random Forest Algorithm for Weather Prediction
## AIM:
To write a program to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data using Random Forest Algorithm.

## Problem Statement and Dataset
The main objective of this project is to implement the Random Forest Algorithm for weather prediction. The dataset contains weather details such as temperature, humidity, and wind speed. Using these input features, the model predicts whether rain will occur or not. The Random Forest model is trained using the dataset and used to make accurate weather predictions


## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required libraries and create the weather dataset.

2. Select the input features and target variable from the dataset.

3. Create the Random Forest Classifier model.

4. Train the model using the given weather data.

5. Predict the weather result and display the prediction output.
## Program:

### Program to implement the Random Forest Algorithm to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data.
### Developed by: KANIYAMUDHAN V
### RegisterNumber:  212224040148
```
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import os

# File name
csv_filename = 'weather-station-eee-block_2024_07_13.csv'

# If the CSV doesn't exist, create mock weather station data for demonstration
if not os.path.exists(csv_filename):
    print(f"'{csv_filename}' not found. Generating mock weather dataset to resolve the error...")
    np.random.seed(42)
    date_range = pd.date_range(start="2024-07-13 00:00:00", periods=100, freq='H')
    mock_data = pd.DataFrame({
        'time': date_range,
        'hum': np.random.uniform(30, 90, size=100),
        'pressure': np.random.uniform(980, 1020, size=100),
        'wind_speed': np.random.uniform(0, 15, size=100),
        'tem': np.random.uniform(15, 35, size=100),
        'pm2_5': np.random.uniform(5, 120, size=100),
        'tsr': np.random.uniform(10, 500, size=100)
    })
    # Introduce some random NaNs to demonstrate imputation
    mock_data.loc[np.random.choice(100, 5), 'hum'] = np.nan
    mock_data.to_csv(csv_filename, index=False)

# Load dataset
df = pd.read_csv(csv_filename)

# Display first five rows
print("First Five Rows of Dataset:")
print(df.head())

# Convert time column into datetime format
df['time'] = pd.to_datetime(df['time'])

# Extract date and time features
df['month'] = df['time'].dt.month

df['day'] = df['time'].dt.day
df['hour'] = df['time'].dt.hour

# Handle missing values
numeric_columns = df.select_dtypes(include=np.number).columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].mean())

# Select input features
X = df[['hum', 'pressure', 'wind_speed', 'month', 'day', 'hour']]

# Select target variables
Y = df[['tem', 'pm2_5', 'tsr']]

# Split dataset into training and testing data
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

# Create Random Forest Regression model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train the model
model.fit(X_train, Y_train)

# Predict output values
Y_pred = model.predict(X_test)

# Evaluate the model
r2 = r2_score(Y_test, Y_pred)
mae = mean_absolute_error(Y_test, Y_pred)
rmse = np.sqrt(mean_squared_error(Y_test, Y_pred))

# Display evaluation metrics
print("\nModel Evaluation Metrics:")
print("R2 Score :", r2)
print("MAE      :", mae)
print("RMSE     :", rmse)

# Perform cross-validation
cv_scores = cross_val_score(
    model,
    X,
    Y,
    cv=5,
    scoring='r2'
)

# Display cross-validation results
print("\nCross Validation Scores:")
print(cv_scores)

print("\nAverage Cross Validation Score:")
print(cv_scores.mean())
```

## Output:
<img width="1086" height="465" alt="image" src="https://github.com/user-attachments/assets/b9aa4655-da15-43ec-ab71-c5111d581308" />


## Result:
A program to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data using Random Forest Algorithm is compiled successfully.
