import pandas as pd
import os
import glob
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'NFLD_UltraSound_Image_&_Clinical_Dataset', 'Clinical_data.xlsx')
IMAGE_DIR = os.path.join(BASE_DIR, 'NFLD_UltraSound_Image_&_Clinical_Dataset', 'images')

def prepare():
    print("Starting data preparation...")
    
    # 1. Load clinical data
    df = pd.read_excel(DATA_PATH)
    
    # 2. Impute missing values
    df['Waist_cm'] = df['Waist_cm'].fillna(df['Waist_cm'].median())
    df['Glucose'] = df['Glucose'].fillna(df['Glucose'].median())
    
    # 3. Label Mapping and Encoding
    # Target: Liver Grade( Normal=0, Benign=1, Malignant=2)
    target_col = 'Liver Grade( Normal=0, Benign=1, Malignant=2)'
    
    # 4. Map Image Paths
    image_paths = []
    classes = ['normal', 'benign', 'malignant']
    
    # Map the labels to folder names
    label_to_folder = {0: 'normal', 1: 'benign', 2: 'malignant'}
    
    for idx, row in df.iterrows():
        patient_id = row['ID']
        grade = row[target_col]
        folder = label_to_folder[int(grade)]
        
        # Check for the image
        img_p = os.path.join(IMAGE_DIR, folder, f"{patient_id}.jpg")
        if os.path.exists(img_p):
            image_paths.append(img_p)
        else:
            print(f"Warning: Image for {patient_id} not found at {img_p}")
            image_paths.append(None)
            
    df['image_path'] = image_paths
    
    # Drop rows without images (if any)
    df = df.dropna(subset=['image_path']).reset_index(drop=True)
    
    # 5. Feature Scaling
    features = ['Age', 'Gender(Female=1,Male=2)', 'BMI', 'Waist_cm', 'ALT', 'AST', 
                'Glucose', 'Cholesterol', 'LDL', 'HDL', 'Triglycerides']
    
    scaler = StandardScaler()
    df[features] = scaler.fit_transform(df[features])
    
    # Save processed dataframe
    df.to_csv('processed_dataset.csv', index=False)
    
    # Save scaling parameters for inference
    import joblib
    joblib.dump(scaler, 'clinical_scaler.joblib')
    
    print(f"Preprocessing complete! {len(df)} samples processed.")
    print(f"Saved to 'processed_dataset.csv' and 'clinical_scaler.joblib'")

if __name__ == "__main__":
    prepare()
