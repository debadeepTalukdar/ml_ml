from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

app = FastAPI(title="Pokemon Battle Predictor API")
model = joblib.load("pokemon_model.pkl")

class BattleRequest(BaseModel):          # CHANGED: 2 fields -> 6 fields
    hp_diff: float
    attack_diff: float
    defense_diff: float
    sp_atk_diff: float
    sp_def_diff: float
    speed_diff: float

@app.get("/")
def home():
    return {"message": "Pokemon Predictor API is running"}

@app.post("/predict")
def predict(data: BattleRequest):
    df = pd.DataFrame(                    # CHANGED: 6 values, 6 column names
        [[data.hp_diff, data.attack_diff, data.defense_diff,
          data.sp_atk_diff, data.sp_def_diff, data.speed_diff]],
        columns=['HP_Diff', 'Attack_Diff', 'Defense_Diff',
                 'Sp. Atk_Diff', 'Sp. Def_Diff', 'Speed_Diff'])
    prediction = model.predict(df)[0]
    return {"winner_predicted": int(prediction)}
