import pandas as pd
import numpy as np
import pickle
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor

# Load dataset
df = pd.read_csv(r"C:\Users\MOUNIKA KAMUJU\Downloads\regression dataset1\taxi_trip_pricing.csv")

# Preprocessing
df['Traffic_Conditions'] = df['Traffic_Conditions'].map({'Low':0,'Medium':1,'High':2})

num_cols = ['Trip_Distance_km','Passenger_Count','Base_Fare',
            'Per_Km_Rate','Per_Minute_Rate',
            'Trip_Duration_Minutes','Traffic_Conditions']

cat_cols = ['Time_of_Day','Day_of_Week','Weather']

# Handle missing values
si = SimpleImputer(strategy='median')
df[num_cols] = si.fit_transform(df[num_cols])

# One-hot encoding
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Drop extra columns
df = df.drop(['Time_of_Day_Evening','Time_of_Day_Morning',
              'Time_of_Day_Night','Day_of_Week_Weekend',
              'Weather_Rain','Weather_Snow'], axis=1)

# Remove rows where target is missing
df = df.dropna(subset=['Trip_Price'])

# Features and target
X = df.drop('Trip_Price', axis=1)
y = df['Trip_Price']

# Train model
model = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    random_state=42
)

model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model saved!")