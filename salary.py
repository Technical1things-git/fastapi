from fastapi import FastAPI,Form    
from sklearn.impute import SimpleImputer    
from pydantic import BaseModel 
import pandas as pd 
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline,make_pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import PowerTransformer, MinMaxScaler, StandardScaler

app = FastAPI(title="Salary Prediction API")
class SalaryInput(BaseModel):
    work_year: float
    experience_level: str
    employment_type: str
    job_title: str
    salary: float
    salary_currency: str
    employee_residence: str
    remote_ratio: float
    company_location: str
    company_size: str


df = pd.read_csv('D:/fastapi/salaries.csv')

y = df["salary_in_usd"]
X = df.drop(columns=["salary_in_usd"])

categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numerical_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

full_pipeline = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("power", PowerTransformer(standardize=False)),
        ("scaler", StandardScaler())]), numerical_cols),
        ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_cols)
])
pipeline_model = Pipeline([
    ("preprocessor", full_pipeline),
    ("regressor", LinearRegression())
])


pipeline_model.fit(X, y)
@app.post("/predict")
def predict_salary(data: SalaryInput):
    df_input = pd.DataFrame([data.dict()])
    prediction = pipeline_model.predict(df_input)
    return {"predicted_salary": round(prediction[0], 2)}



