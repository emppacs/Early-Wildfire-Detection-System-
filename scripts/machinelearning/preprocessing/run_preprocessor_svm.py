import os
import numpy as np
import joblib 
from sklearn.preprocessing import StandardScaler
from preprocessor_svm import load_images, extract_hog_features



# Define Paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir)) 
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

# Define all the file names for saving:
TRAIN_FEATURES_FILE = 'train_processed_svm.joblib' 
TRAIN_LABELS_FILE = 'train_labels_svm.joblib'
TEST_FEATURES_FILE = 'test_processed_svm.joblib'
TEST_LABELS_FILE = 'test_labels_svm.joblib'
SCALER_FILE = 'scaler_svm.joblib'

# Define the file we check for existence to skip processing
PROCESSED_DATA_FILE = os.path.join(PROCESSED_DIR, TRAIN_FEATURES_FILE)

# Ensure the processed directory exists
os.makedirs(PROCESSED_DIR, exist_ok=True) 

# Check if the processed data already exists
if os.path.exists(PROCESSED_DATA_FILE):
    print(f"\nProcessed data already exists at {PROCESSED_DATA_FILE}. Skipping preprocessing step.")
    exit(0)

# 1. Load Raw Data (only if processed data doesn't exist)
print("\n1. LOADING RAW IMAGES.... ")
train_fire_images, train_fire_labels = load_images(os.path.join(RAW_DIR, "train", "fire"), 1)
train_nofire_images, train_nofire_labels = load_images(os.path.join(RAW_DIR, "train", "nofire"), 0)
test_fire_images, test_fire_labels = load_images(os.path.join(RAW_DIR, "test", "fire"), 1)
test_nofire_images, test_nofire_labels = load_images(os.path.join(RAW_DIR, "test", "nofire"), 0)

# Combine datasets
X_train_raw = train_fire_images + train_nofire_images
y_train = np.array(train_fire_labels + train_nofire_labels)
X_test_raw = test_fire_images + test_nofire_images
y_test = np.array(test_fire_labels + test_nofire_labels)

print(f"Train samples: {len(X_train_raw)}, Test samples: {len(X_test_raw)}")

# 2. Feature Extraction
print("\n2. EXTRACTING HOG FEATURES....")
X_train = extract_hog_features(X_train_raw)
X_test = extract_hog_features(X_test_raw)

print(f"HOG Training features shape: {X_train.shape}")
print(f"HOG Test features shape: {X_test.shape}")

# 3. Scaling Extracted Features
print("\n3. SCALING FEATURES.... ")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features scaled using StandardScaler.")

# 4. Save Processed Features and Labels
print("\n4. SAVING PROCESSED DATA.... ")

# Save the final, scaled numerical features (X_train)
joblib.dump(X_train_scaled, PROCESSED_DATA_FILE)

# Save the training labels (y_train)
joblib.dump(y_train, os.path.join(PROCESSED_DIR, TRAIN_LABELS_FILE))

# Save the scaled test features (X_test)
joblib.dump(X_test_scaled, os.path.join(PROCESSED_DIR, TEST_FEATURES_FILE))

# Save the test labels (y_test)
joblib.dump(y_test, os.path.join(PROCESSED_DIR, TEST_LABELS_FILE))

# Save the scaler
joblib.dump(scaler, os.path.join(PROCESSED_DIR, SCALER_FILE))
