import os
import subprocess
import time

# Configuration
SCRIPTS_DIR = "scripts" 

def run_script(script_path, description):
    print("=" * 70)
    print(f"| {description.upper()}")
    print("=" * 70)
    
    start_time = time.time()
    try:
        # Use sys.executable to ensure the correct Python environment is used
        result = subprocess.run(
            ['python', script_path], 
            check=True,
            capture_output=False # Use capture_output=False to show script output directly
        )
        end_time = time.time()
        print(f"\n{description} completed successfully in {end_time - start_time:.2f} seconds.")
    except subprocess.CalledProcessError as e:
        print(f"\nERROR during {description}.")
        print(f"Script failed with return code {e.returncode}.")
        exit(1)
    except FileNotFoundError:
        print(f"\n ERROR: Script not found at {script_path}. Check your path and file name.")
        exit(1)


def main():
    print("\nSTARTING HOG-SVM FIRE CLASSIFICATION PIPELINE.... \n")

    # 1. PREPROCESSING AND FEATURE EXTRACTION
    preprocessing_path = os.path.join(SCRIPTS_DIR, "machinelearning", "preprocessing", "run_preprocessor_svm.py")
    run_script(preprocessing_path, "1. Data Loading, HOG Feature Extraction & Scaling")

    # 2. MODEL TRAINING
    training_path = os.path.join(SCRIPTS_DIR, "machinelearning", "training", "training_svm.py")
    run_script(training_path, "2. Training SVM Classifier")

    # 3. EVALUATION AND REPORTING
    evaluation_path = os.path.join(SCRIPTS_DIR, "machinelearning", "evaluation_svm.py")
    run_script(evaluation_path, "Model Evaluation and Reporting")



if __name__ == "__main__":
    main()