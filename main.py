from fastapi import FastAPI, UploadFile, File
import pandas as pd
import joblib
import io

app = FastAPI(title="Baseball Win Predictor API")

# Load the frozen model into memory when the server starts
model = joblib.load('baseball_win_model.joblib')

@app.get("/")
def read_root():
    return {"message": "API is live. Send a POST request with a CSV to /predict"}

@app.post("/predict")
async def predict_wins(file: UploadFile = File(...)):
    # 1. Read the uploaded CSV file
    contents = await file.read()
    df_predict = pd.read_csv(io.BytesIO(contents))
    
    # 2. Extract features (drop ID just like we did in training)
    features = [col for col in df_predict.columns if col != 'ID']
    X_predict = df_predict[features]
    
    # 3. Generate predictions
    predictions = model.predict(X_predict)
    
    # 4. Format and return the results
    result_df = pd.DataFrame({
        'ID': df_predict['ID'] if 'ID' in df_predict.columns else range(len(predictions)),
        'Predicted_W': predictions
    })
    
    # Convert to a list of dictionaries for clean JSON output
    return result_df.to_dict(orient='records')