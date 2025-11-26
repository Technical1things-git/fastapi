from fastapi import FastAPI # type: ignore
from typing import Annotated
app = FastAPI()


@app.get("/")
async def home():
    return {"message": "I am tanmeen"}
@app.get("/tanmeen")
async def root():
    return {"message": "Welcome to home page"}

@app.post("/register")
def register(id: Annotated[int, "Form"], name: Annotated[str, "Form"]):
    return {"message": f"welcome! {name} to the futuretech"}