import joblib
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from config import settings
from contextlib import contextmanager


proc_dir = settings.Project_DIR/'data'/'processed'
model_dir = settings.Project_DIR/'models'

class Model:

    @contextmanager
    def processing_time():
        start_time = time.time()
        yield
        end_time = time.time()
        print(f"Modelling time: {int((end_time - start_time)/60)} Minutes")


    def build_and_save():

        # inform the user
        print('Model is now being built.....It will take awhile')

        # load the processed file
        with open(proc_dir/'train_processed_data.pkl', 'rb') as f:
            data_images = pickle.load(f)
        
        # create a dataframe
        df = pd.DataFrame(data_images['X'])
        df['target'] = data_images['y']

        X = df.drop('target', axis=1)
        y = df['target']
        

        with Model.processing_time():

            # 1. Define the parameter grid for GridSearchCV
            # These ranges are illustrative; you might need to adjust them based on your dataset
            param_grid = {
                'n_estimators': [100, 150], #[50, 100, 150],  # Number of trees in the forest
                'max_features': ['sqrt', 'log2'], #['sqrt', 'log2', None], # Number of features to consider at each split
                'max_depth': [None, 10, 20], #[None, 10, 20],      # Maximum depth of the tree (None means full depth)
                'min_samples_leaf': [1, 2, 4], # [1, 2, 4]     # Minimum number of samples required to be at a leaf node
            }

            # 3. Initialize GridSearchCV
            # We'll use a RandomForestClassifier as the estimator
            rf_classifier = RandomForestClassifier(random_state=42)

            grid_search = GridSearchCV(estimator=rf_classifier,
                                    param_grid=param_grid,
                                    cv=5, # 5-fold cross-validation
                                    n_jobs=-1, # Use all available CPU cores
                                    verbose=1, # Display progress
                                    scoring='accuracy') # Metric to optimize

            # 4. Fit GridSearchCV to the training data
            print("\nStarting Grid Search...")
            grid_search.fit(X, y)
            print("Grid Search complete.")

            # 5. Print the best parameters and the best score
            # result = 
            print(f"Model Report: {grid_search.best_params_}")
            print({'Best cross-validation accuracy': grid_search.best_score_})
            # Save
            joblib.dump(grid_search.best_estimator_, model_dir/'fire_detection_model.joblib')

