# run in terminal:  python -m uvicorn scripts.database.api:app --reload
from fastapi import FastAPI
import sqlite3
from datetime import datetime
from pydantic import BaseModel

app = FastAPI()
DB_NAME = 'wildfire_detection.db'

# Pydantic Model (Ensures incoming POST requests have the right structure and types)
class ModelMetrics(BaseModel):
    model: str
    datetime: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float

# POST endpoint to receive metrics JSON from evaluation.py
# inserts them into the SQLite database
@app.post("/results")
def save_model_metrics(metrics: ModelMetrics):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO models (model, datetime, accuracy, precision, recall, f1_score)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (metrics.model, metrics.datetime, metrics.accuracy, metrics.precision, metrics.recall, metrics.f1_score))

    conn.commit()
    conn.close()
    return {"message": "Model metrics saved successfully"}


# get endpoint to fetch all stored metrics from the database
@app.get("/results")
def get_model_metrics():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row 
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM models")
    rows = cursor.fetchall()
    conn.close()

    # converts each row into a dictionary to return as JSON
    return [dict(row) for row in rows]                  

# put/update endpoint to update metrics
@app.put("/results/{model_id}")
def update_model_metrics(model_id: int, metrics: ModelMetrics):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        UPDATE models
        SET model = ?, datetime = ?, accuracy = ?, precision = ?, recall = ?, f1_score = ?
        WHERE id = ?
    ''', (metrics.model, metrics.datetime, metrics.accuracy, metrics.precision, metrics.recall, metrics.f1_score, model_id))

    conn.commit()
    conn.close()
    return {"message": f"Model metrics with id {model_id} updated successfully"}

# delete endpoint to delete metrics
@app.delete("/results/{model_id}")
def delete_model_metrics(model_id: int):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM models WHERE id = ?", (model_id,))
    conn.commit()
    conn.close()
    return {"message": "Model metrics deleted successfully"}