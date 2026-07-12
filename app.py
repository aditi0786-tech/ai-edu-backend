from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tensorflow as tf
import numpy as np
import joblib
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

app = FastAPI()

# SECURITY BLOCK: Allows Chrome (Flutter Web) to communicate with Python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# The model expects a fixed window of 4 weeks, each with 4 features
# in this exact order: study hours, screen time, attendance, quiz score.
SEQ_LEN = 4
NUM_FEATURES = 4
# Index of the quiz-score feature (the model's prediction target).
QUIZ_FEATURE_IDX = 3

# 1. Load the AI Brain, Vector DB, and Scaler
model = tf.keras.models.load_model("lstm_student_model.h5")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = Chroma(persist_directory="./syllabus_vector_db", embedding_function=embeddings)
scaler = joblib.load("feature_scaler.pkl")

# Define the exact data structure the API expects
class StudentData(BaseModel):
    history: list[list[float]]

    class Config:
        json_schema_extra = {
            "example": {
                "history": [
                    [3.5, 4.0, 85.0, 70.0],
                    [3.0, 4.5, 80.0, 65.0],
                    [2.0, 5.0, 70.0, 55.0],
                    [1.5, 6.0, 60.0, 45.0]
                ]
            }
        }

@app.post("/predict_risk")
async def predict_risk(data: StudentData): 
    # 2. Extract raw data from mobile app
    raw_history = np.array(data.history, dtype=float)

    # 2b. Validate the shape BEFORE it reaches the scaler/model, so a
    # malformed request returns a clear 422 instead of a raw 500 crash.
    if raw_history.shape != (SEQ_LEN, NUM_FEATURES):
        raise HTTPException(
            status_code=422,
            detail=(
                f"history must be exactly {SEQ_LEN} weeks x {NUM_FEATURES} "
                f"features, got shape {raw_history.shape}."
            ),
        )

    # 3. Scale the raw data
    scaled_history = scaler.transform(raw_history)

    # 4. Reshape for LSTM (1 student, 4 weeks, 4 features)
    input_seq = scaled_history.reshape(1, SEQ_LEN, NUM_FEATURES)

    # 5. Get prediction (the model outputs a MinMax-normalized 0..1 value)
    prediction = model.predict(input_seq)
    normalized_score = float(prediction[0][0])

    # 5b. Convert the normalized output back into a real quiz score (0..100)
    # using the same scaling that was fit on the quiz-score column, so the
    # mobile app can display a meaningful number.
    quiz_min = float(scaler.data_min_[QUIZ_FEATURE_IDX])
    quiz_max = float(scaler.data_max_[QUIZ_FEATURE_IDX])
    predicted_score = normalized_score * (quiz_max - quiz_min) + quiz_min
    predicted_score = max(0.0, min(100.0, predicted_score))

    # 6. Trigger RAG if the predicted quiz score is low (below 50/100)
    advice = "Keep up the excellent work!"
    if predicted_score < 50.0:
        docs = vector_db.similarity_search("How to improve quiz scores in struggling topics?", k=2)
        advice = f"Focus on these areas: {[d.page_content for d in docs]}"

    return {"predicted_score": round(predicted_score, 1), "advice": advice}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)