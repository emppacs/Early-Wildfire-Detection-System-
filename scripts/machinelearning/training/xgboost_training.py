# ------------------------------------------------------------------------------
#  Model Training: XGBoost Classifier
# ------------------------------------------------------------------------------

# XGBoost (Extreme Gradient Boosting) offers speedy performance. It builds an ensemble of decision trees (forest), sequentially weighting the sum of all trees' predictions.


# ----- Imports ----------------------------------------------------------------

import joblib
import numpy as np
from pathlib import Path
import sys
from datetime import datetime
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
from xgboost import XGBClassifier as xgb

# Add project root to Python path for imports
BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))


# ----- Load processed NPZ data ----------------------------------------------

def load_npz_split(processed_dir: Path, split: str):
	npz_path = processed_dir / f"{split}.npz"
	data = np.load(npz_path)
	return data["X"], data["y"]


# ----- Train XGBoost ---------------------------------------------------------

def train_xgb(X_train, y_train, X_val=None, y_val=None):
	model = xgb(
		seed=0, # Set for training reproducibility (e.g., compare runs)
		tree_method="hist", # Efficient histogram-based greedy algorithm for faster training on large datasets
		max_depth=6, # Depth of each tree; typical values: 3-10; deeper trees can model more complex patterns but may overfit
		n_estimators=300, # Number of trees in the ensemble; more trees can improve performance but increase training time
		learning_rate=0.02, # Step size shrinkage used in update to prevent overfitting; typical values: 0.01-0.3
		subsample=0.8, # Fraction of training samples used per tree; typical values: 0.5-1.0
		colsample_bytree=0.8, # Fraction of features used per tree; typical values: 0.5-1.0
		n_jobs=-1, # -1 = Use all CPU cores for parallel processing; 1 = no parallel processing; >1 = number of threads to use
		objective="binary:logistic", # Binary classification with logistic regression
		eval_metric="logloss" # Logarithmic loss for binary classification; use logloss or error for classification
	)
	eval_set = [(X_train, y_train)]
	if X_val is not None and y_val is not None:
		eval_set.append((X_val, y_val))
	
	# 'Total' for progress bar should == the n_estimators value
	with tqdm(total=300, desc="\nTraining XGBoost", colour="blue"):
		model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
	return model


# ----- Get Save Path ----------------------------------------------------------

def find_project_root(start: Path = None):
    start = Path(start or __file__).resolve()
    for p in [start] + list(start.parents):
        if (p / "README.md").exists() or (p / ".git").exists():
            return p
    raise RuntimeError("Project root (README.md or .git) not found")

PROJECT_ROOT = find_project_root()
models_dir = PROJECT_ROOT / "models"
models_dir.mkdir(parents=True, exist_ok=True)


# ----- Main ------------------------------------------------------------------

if __name__ == "__main__":
	base_dir = BASE_DIR
	processed = base_dir / "data" / "processed"

	# Ensure processed files exist; if not, build them
	if not (processed / "train_processed_xgb.npz").exists():
		from scripts.preprocessing.twd_prep_pil import build_and_save_all_processed
		print("Processed NPZ not found; building now...")
		build_and_save_all_processed()

	X_train, y_train = load_npz_split(processed, "train_processed_xgb")
	X_val, y_val     = load_npz_split(processed, "val_processed_xgb")
	X_test, y_test   = load_npz_split(processed, "test_processed_xgb")

	model = train_xgb(X_train, y_train, X_val, y_val)

	y_pred = (model.predict_proba(X_test)[:, 1] > 0.5).astype(int)
	print("Confusion Matrix (test):")
	print(confusion_matrix(y_test, y_pred))
	print("\nClassification Report (test):")
	print(classification_report(y_test, y_pred, target_names=["nofire", "fire"]))

	# Save the model as a pickle file to the saved models directory
	# Error handling
	try:
		now = datetime.now()
		name_model = "xgb"
		name_datetime = "%Y%m%d_%H%M%S"
		name_ext = ".pkl"
		filename = now.strftime(f"model_{name_datetime}_{name_model}{name_ext}")
		filepath = models_dir / filename

		joblib.dump(model, filepath)
		print(f"This model was successfully saved to {filepath}.")
	except Exception as e:
		print(f"Failed to save model to {filepath}: {e}")
		raise