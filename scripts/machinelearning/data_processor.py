import os
import cv2
import pickle
import numpy as np
import time
from src.utils.local_file import LocalFile
from pathlib import Path
from contextlib import contextmanager
import matplotlib.pyplot as plt
import itertools as itool
from config import settings

proc_dir = settings.Project_DIR/'data'/'processed'

class FireDataset:
    def __init__(self):
        local = LocalFile()
        self.path = local.folder_path()


    def content(self):
        folders = {}
        root = os.path.abspath(self.path)

        for path, _, files in os.walk(root):
            if len(files) > 0:
                roots = root.split(os.sep)
                paths = path.split(os.sep)
                rp = []
                for r, p in itool.zip_longest(roots, paths):
                    
                    if r is None:
                        rp.append(p)
                
                folders.update({str(rp): len(files)})
        
        return folders
    
    def show(self):
        data = self.content()

        labels = list({ eval(key)[0] for key in data.keys() })

        Xfire, Xnofire = [], []
        for k, v in data.items():
            if eval(k)[1] == 'fire':
                Xfire.append(v)
            else:
                Xnofire.append(v)

        width = .35
        fig, ax = plt.subplots(1, 2, figsize=(10, 6))
        x = np.arange(len(labels))
        ax[0].bar(x-width/2, Xfire, width, color='gold', label='fire')
        ax[0].bar(x+width/2, Xnofire, width, color='green', label='no fire')
        plt.xticks(x, labels)
        total = [sum(Xfire), sum(Xnofire)]
        
        # pie chart
        ax[1].pie(total, labels=['fire', 'No fire'])
        
        plt.legend()
        plt.tight_layout()
        plt.show()
        
class FireDetectionPreprocessor:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        

    def validate_image(self, image_path):
        """
        Image Validation
        Returns: True if valid, False if invalid
        """
        # 1. Check if file exists
        if not Path(image_path).exists():
            return False
        
        # 2. Try to read the image
        img = cv2.imread(image_path)
        
        # 3. Check if image was loaded successfully
        if img is None:
            return False
        
        # 4. Check if image has content
        if img.size == 0:
            return False
        
        # 5. Check image dimensions
        if img.shape[0] == 0 or img.shape[1] == 0:
            return False
        return True
    
    def preprocess_single_image(self, image_path):

        # FIRST validate the image
        if not self.validate_image(image_path):  # ← VALIDATE HERE
            return None

        # Read and resize
        img = cv2.imread(image_path)
        img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_AREA)
        
        # convert to standard color
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # EXTRACT FEATURES ← NEW STEP
        features = self.extract_features(img)
        
        # Normalize
        img = features.astype(np.float32) / 255.0 #

        return np.array(img)
    
    
    def extract_features(self, img):
        """
        Extract features for Random Forest
        Returns: feature vector (1D array)
        """
        # Convert to HSV for color analysis
        img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        
        features = []
        
        # 1. FIRE COLOR FEATURES
        lower_fire = np.array([0, 100, 100])
        upper_fire = np.array([35, 255, 255])
        fire_mask = cv2.inRange(img_hsv, lower_fire, upper_fire)
        fire_ratio = np.sum(fire_mask > 0) / fire_mask.size
        features.append(fire_ratio)
        
        # 2. COLOR CHANNEL STATISTICS
        features.append(np.mean(img[:, :, 0]))  # Red mean
        features.append(np.mean(img[:, :, 1]))  # Green mean
        features.append(np.mean(img[:, :, 2]))  # Blue mean
        
        # 3. BRIGHTNESS & SATURATION
        features.append(np.mean(img_hsv[:, :, 2]))  # Brightness (Value)
        features.append(np.mean(img_hsv[:, :, 1]))  # Saturation
        
        # 4. TEXTURE (Edge density)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        edge_density = np.sum(edges > 0) / edges.size
        features.append(edge_density)

        # 8. Color Variance - How much colors vary in image
        color_variance = np.var(img, axis=(0, 1)).mean()  # Average of RGB variances
        features.append(color_variance)

        # 9. Fire Region Size - Size of largest fire-colored area
        img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        lower_fire = np.array([0, 100, 100])
        upper_fire = np.array([35, 255, 255])
        fire_mask = cv2.inRange(img_hsv, lower_fire, upper_fire)
        
        # Find contours of fire regions
        contours, _ = cv2.findContours(fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            largest_area = cv2.contourArea(largest_contour) / (img.shape[0] * img.shape[1])
        else:
            largest_area = 0
        features.append(largest_area)

        # 10. Red Dominance - How dominant red is compared to other colors
        red_dominance = np.mean(img[:, :, 0]) / (np.mean(img[:, :, 1]) + np.mean(img[:, :, 2]) + 1e-8)
        features.append(red_dominance)
        
        return np.array(features)
    
    @contextmanager
    def processing_time(self):
        start_time = time.time()
        yield
        end_time = time.time()
        print(f"Processing time: {int((end_time - start_time)/60)} Minutes")


    def run(self, test=False):

        local = LocalFile()
        
        with self.processing_time():
            # You need to build train_test_folder
            fire_images, non_fire_images = local.get_fire_dataset_folder()

            # Extract features from ALL images
            fire_features = []
            fire_labels = []

            for image_path in fire_images:
                features = self.preprocess_single_image(image_path)
                if features is not None:
                    fire_features.append(features)
                    fire_labels.append(1)  # 1 = fire

            for image_path in non_fire_images:
                features = self.preprocess_single_image(image_path) 
                if features is not None:
                    fire_features.append(features)
                    fire_labels.append(0)  # 0 = no fire

            X = np.array(fire_features)  # Features
            y = np.array(fire_labels)    # Labels

            # Flatten the image: Transfrom to 2D
            # num_images, height, width, channels = X.shape
            # X = X.reshape(num_images, height*width*channels)

            # save 
            data = {'X': X, 'y': y}

            filename = proc_dir/'test_processed_data.pkl' if test else proc_dir/'train_processed_data.pkl'
            
            with open(filename, 'wb') as f:
                pickle.dump(data, f)


