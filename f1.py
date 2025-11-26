from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
import numpy as np
import pandas as pd


app = FastAPI(title="California Housing Price Prediction API")

# Train pipeline on startup
df = pd.read_csv('D:/fastapi/california_housing.csv')

X = df.drop(columns=["median_house_value"])
y = df["median_house_value"]

pipline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])

pipline.fit(X, y)

#Input model for API
class HousingInput(BaseModel):
    longitude: float
    latitude: float
    housing_median_age: float
    total_rooms: float
    total_bedrooms: float
    population: float
    households: float
    median_income: float

# prediction endpoint
@app.post("/predict")
def predict_price(data: HousingInput):
    input_data = np.array([[ 
        data.MedInc, data.HouseAge, data.AveRooms,
        data.AveBedrms, data.Population, data.AveOccup,
        data.Latitude, data.Longitude
    ]])
    
    prediction = Pipeline.predict(input_data)[0]

    return {"Predicted House Value": float(prediction)}
