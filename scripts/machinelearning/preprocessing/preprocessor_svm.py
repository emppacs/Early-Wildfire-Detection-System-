import os
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from skimage.feature import hog


# HOG Parameters
TARGET_SIZE = (128, 128)
HOG_ORIENTATIONS = 9
HOG_CELL_SIZE = (8, 8)
HOG_BLOCK_SIZE = (2, 2)
HIST_BINS = 8 # Added for color histogram bin count

# Set decompression limit to a higher value to avoid decompression bomb warnings
Image.MAX_IMAGE_PIXELS = 200000000


# Fixes common JPEG corruption errors by re-saving images using PIL.
def fix_jpeg_sos_parameters(image_folder):                                                              
    for filename in os.listdir(image_folder):
        if filename.lower().endswith((".jpg", ".jpeg")):
            image_path = os.path.join(image_folder, filename)
            try:
                # Open with PIL
                with Image.open(image_path) as img:
                    img = img.convert("RGB")
                    # Re-save the image to correct potential issues
                    img.save(image_path, "JPEG")                                                       
            except Exception:
                pass


# Loads images from a folder, resizes them, and returns a list of images and labels.
def load_images(folder_path, label):                                                                    
    images = []
    labels = []

    # Apply fix to the folder before loading
    fix_jpeg_sos_parameters(folder_path) 

    for filename in os.listdir(folder_path):
        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path)

        if img is not None:
            # Resize and append
            img = cv2.resize(img, TARGET_SIZE)
            images.append(img)
            labels.append(label)

    return images, labels


# Added function: Color Extraction
def extract_color_histogram(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Calculate histogram using 8 bins for Hue, Saturation, and Value
    hist = cv2.calcHist([hsv], [0, 1, 2], None,
                        [HIST_BINS, HIST_BINS, HIST_BINS],
                        [0, 180, 0, 256, 0, 256])
    
    # Normalize and flatten the histogram
    cv2.normalize(hist, hist)
    return hist.flatten()   


# Modified function: feature fusion of HOG and Color Histogram
def extract_hog_features_and_color_histogram(image):

    # 1. HOG Feature Extraction (Shape)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hog_features = hog(gray,
                       orientations=HOG_ORIENTATIONS,
                       pixels_per_cell=HOG_CELL_SIZE,
                       cells_per_block=HOG_BLOCK_SIZE,
                       visualize=False)
    
    # 2. Color Histogram Extraction (Color)
    color_features = extract_color_histogram(image)

    # 3. Feature Fusion: concatenate the two vectors (HOG and Color Histogram features)
    compiled_features = np.concatenate((hog_features, color_features))
    return compiled_features


# Modified function: Extract HOG features for a list of images
def extract_hog_features(images):                                                                       
    features = []
    for img in tqdm(images, desc="Extracting HOG+Color features"):
        combined_feature = extract_hog_features_and_color_histogram(img)
        features.append(combined_feature)
    return np.array(features)