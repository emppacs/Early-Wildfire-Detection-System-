import os
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from datetime import datetime
from pathlib import Path

# Define Paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir)) 
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True) # Ensure model directory exists

# File Names
TRAIN_FEATURES_FILE = 'train_processed_svm.joblib'
TRAIN_LABELS_FILE = 'train_labels_svm.joblib' 

# 1. Load Processed Data
print("\n1. LOADING PROCESSED FEATURES.... ")
try:
    X_train = joblib.load(os.path.join(PROCESSED_DIR, TRAIN_FEATURES_FILE))
    y_train = joblib.load(os.path.join(PROCESSED_DIR, TRAIN_LABELS_FILE))
    print(f"Training data shape: {X_train.shape}")
except FileNotFoundError:
    print(f"Error: Processed data not found in {PROCESSED_DIR}. Run run_preprocessing.py first.")
    exit(1)


# 2. Hyperparameter Tuning (Grid Search CV)
print("\n2. HYPERPARAMETER TUNING (GRIDSEARCHCV).... ")
svm_grid = GridSearchCV(
    SVC(random_state=42, class_weight='balanced'),
    param_grid={'C': [0.01, 0.1, 1, 10], 
                'gamma': ['scale', 0.01, 0.1],
                'kernel': ['rbf']},
    cv=3,
    scoring='f1',
    n_jobs=-1,
    verbose=2
)
svm_grid.fit(X_train, y_train)
print(f"\nBest parameters: {svm_grid.best_params_}")
print(f"Best cross-validation score: {svm_grid.best_score_:.4f}")
best_model = svm_grid.best_estimator_


# 3. Generate dynamic filename for the saved model
try:
  now = datetime.now()
  name_model = "svm"
  name_datetime = "%Y%m%d_%H%M%S"
  name_ext = ".joblib"

  filename = now.strftime(f"model_{name_datetime}_{name_model}{name_ext}")
  models_path = Path(MODEL_DIR)
  filepath = models_path / filename

  joblib.dump(best_model, filepath)
  print(f"\nThis model was successfully saved to {filepath}.")
except Exception as e:
  print(f"\nFailed to save model to {filepath}: {e}")
  raise

# 3. Base Model Training
# print("\n3. TRAINING BASE SVM MODEL.... ")
# svm_model = SVC(
#     kernel='rbf',
#     C=1,
#     gamma='scale',
#     class_weight='balanced',
#     random_state=42
# )

# If using GridSearch, change the next line to: best_model.fit(X_train, y_train)
# svm_model.fit(X_train, y_train) 
# model_to_save = svm_model # or best_model if using GridSearch