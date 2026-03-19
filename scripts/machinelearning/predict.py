import pickle
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
from scripts.data_processor import FireDetectionPreprocessor
from src.utils.local_file import LocalFile
from config import settings

model_dir = settings.Project_DIR/'models'
proc_dir = settings.Project_DIR/'data'/'processed'

class Predictor:

    def predict():

        print("Testing process started.... takes few minutes!!")

        # Load model (already created with preprocessor)
        model = joblib.load(model_dir/'fire_detection_model.joblib')

        # Open preprocessed training dataset
        with open(proc_dir/'test_processed_data.pkl', 'rb') as f:
            data_images = pickle.load(f)

        df = pd.DataFrame(data_images['X'])
        df['target'] = data_images['y']

        X_test = df.drop('target', axis=1)
        y_test = df['target']

        # Test on unseen test set
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)

        result = {
            'accuracy': round(accuracy, 4),
            'f1_score': round(f1, 4),
            'recall': round(recall, 4),
            'precision': round(precision, 4)
        }

        return result

    def predict_fire(image_path):
        """
        Predict if an image contains fire
        Returns: "FIRE" or "NO FIRE" with confidence
        """

        # Load your model
        model = joblib.load(model_dir/'fire_detection_model.joblib')
        
        # Initialize your preprocessor (same one used for training)
        preprocessor = FireDetectionPreprocessor()

        # Preprocess the image (extract features)
        data_image = preprocessor.preprocess_single_image(image_path)
        
        if data_image is None:
            return "Operation Cancelled: No Image selected"
        
        # Transfrom to 2D
        flattened_images = data_image.reshape(1, -1)

        # Make prediction
        prediction = model.predict(flattened_images)[0]
        probability = model.predict_proba(flattened_images)[0]
        
        # Get confidence
        confidence = probability[prediction]
        
        # return {"FIRE DETECTED": f'{(confidence*100):.2f}% confidence'} if prediction == 1 else {"NO FIRE": f'{(confidence*100):.2f}% confidence'}
        return {'result': 'FIRE' if prediction == 1 else 'NO FIRE', 'confidence': confidence}
        