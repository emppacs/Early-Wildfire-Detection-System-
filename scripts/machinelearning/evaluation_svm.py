import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import requests

DB_NAME = "wildfire_detection.db"
API_URL = "http://127.0.0.1:8000/results"

# add function to save the evaluation results to the database
def save_model_metrics_to_db(model_name, accuracy, precision, recall, f1_score):
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        
        cursor.execute('''
                       INSERT INTO models (model, datetime, accuracy, precision, recall, f1_score)
                       VALUES (?, ?, ?, ?,?, ?)
                       ''', (model_name, datetime.now().isoformat() , accuracy, precision, recall, f1_score)
                       )
        conn.commit()
        conn.close()
        print(f"Saved model metrics to database for model: {model_name}")
        
    except Exception as e:
        print(f"Error saving model metrics to database: {e}")

# add function to post the evaluation results to API
def post_model_metrics_to_api(model_name, accuracy, precision, recall, f1_score):
    payload={
        "model": model_name,
        "datetime": datetime.now().isoformat(),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score
    }

    try:
        response = requests.post(API_URL, json=payload, timeout=5)
        print(f"Posted Results to API: {response.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"Failed to post to API: {e}")

    

# Define Paths
PROJECT_ROOT = os.path.abspath(os.path.join(__file__, os.pardir, os.pardir, os.pardir))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")


# File Names used for loading and saving
MODEL_OUTPUT_FILE = 'model_svm.joblib'
TRAIN_FEATURES_FILE = 'train_processed_svm.joblib'
TRAIN_LABELS_FILE = 'train_labels_svm.joblib'
TEST_FEATURES_FILE = 'test_processed_svm.joblib' 
TEST_LABELS_FILE = 'test_labels_svm.joblib'


# 1. Load Datasets
print("\n1. LOADING MODEL AND TEST/TRAIN DATA.... ")
try:
    # Find the most recent model file
    model_files = [f for f in os.listdir(MODEL_DIR) if f.startswith("model_") and f.endswith("_svm.joblib")]
    if not model_files:
        raise FileNotFoundError("No SVM model files found in models directory")
    
    # Get the full paths and find the most recent
    model_paths = [os.path.join(MODEL_DIR, f) for f in model_files]
    latest_model = max(model_paths, key=os.path.getctime)
    print(f"Loading model: {os.path.basename(latest_model)}")


    # Load the trained model
    svm_model = joblib.load(latest_model)
    
    # Load Test Data (Features and Labels)
    X_test = joblib.load(os.path.join(PROCESSED_DIR, TEST_FEATURES_FILE))
    y_test = joblib.load(os.path.join(PROCESSED_DIR, TEST_LABELS_FILE))

    # Load Training Data (Features and Labels)
    X_train = joblib.load(os.path.join(PROCESSED_DIR, TRAIN_FEATURES_FILE))
    y_train = joblib.load(os.path.join(PROCESSED_DIR, TRAIN_LABELS_FILE))
    
except FileNotFoundError:
    print("Error: Required model or data files not found. Ensure training completed successfully.")
    exit(1)

# 2. Prediction
print("\n2. GENERATING PREDICTIONS.... ")
y_test_pred = svm_model.predict(X_test)
y_train_pred = svm_model.predict(X_train)

# 3. Evaluate and Print Performance Metrics
train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)


print("\n3. PERFORMANCE METRICS.... ")
print(f"Training Accuracy: {train_acc:.4f}")
print(f"Test Accuracy:     {test_acc:.4f}")
print(f"Performance Gap:   {(train_acc - test_acc):.4f}")

print(f"\nTest Precision: {(test_precision):.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test F1-Score: {test_f1 :.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_test_pred, target_names=['No-Fire','Fire']))


# Save the evaluation results to the database
save_model_metrics_to_db(
    model_name=os.path.basename(latest_model),
    accuracy=test_acc,
    precision=test_precision,
    recall=test_recall,
    f1_score=test_f1
)

# post the evaluation results to api
post_model_metrics_to_api(
    model_name=os.path.basename(latest_model),
    accuracy=test_acc,
    precision=test_precision,
    recall=test_recall,
    f1_score=test_f1
)


# 4. Plot Confusion Matrix
print("\n4. CONFUSION MATRIX.... ")
cm = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No-Fire','Fire'], yticklabels=['No-Fire','Fire'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (HOG + SVM)")
plt.show()