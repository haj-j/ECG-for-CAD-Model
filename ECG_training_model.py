import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, confusion_matrix, 
                            classification_report, roc_auc_score)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
import joblib
import wfdb
import os
import sys
from datetime import datetime

# Configure display settings
pd.set_option('display.max_columns', 50)
plt.style.use('ggplot')

# Constants
FS = 360  # Sampling frequency
SEGMENT_LENGTH = 5  # seconds
CLASSES = ['Normal', 'CAD']
DATASET_PATH = r"C:\Users\HP\Desktop\CaD File dataset 1\mit-bih-arrhythmia-database-1.0.0"

def extract_features(signal):
    """Extract handcrafted features from ECG segment"""
    features = []
    
    # Time-domain features
    features.extend([
        np.mean(signal),
        np.std(signal),
        np.min(signal),
        np.max(signal),
        np.median(signal),
        ((signal[:-1] * signal[1:]) < 0).sum()  # Zero crossing rate
    ])
    
    # Percentiles
    features.extend(np.percentile(signal, [10, 25, 75, 90]))
    
    # Frequency-domain features
    fft_vals = np.abs(np.fft.rfft(signal))
    features.extend([
        np.mean(fft_vals),
        np.std(fft_vals),
        fft_vals.max(),
        fft_vals.argmax()
    ])
    
    return np.array(features)

def load_and_validate_data():
    """Load and validate ECG data from MIT-BIH database"""
    print(f"\n{'='*50}\nLoading ECG data from: {DATASET_PATH}\n{'='*50}")
    
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found at: {DATASET_PATH}")
    
    features = []
    labels = []
    record_files = [f for f in os.listdir(DATASET_PATH) if f.endswith('.dat')]
    record_ids = [f.split('.')[0] for f in record_files]
    
    for record_id in record_ids[:10]:  # Process first 10 records
        try:
            record = wfdb.rdrecord(os.path.join(DATASET_PATH, record_id))
            annotation = wfdb.rdann(os.path.join(DATASET_PATH, record_id), 'atr')
            
            ecg_lead = record.p_signal[:, 0]  # Use first lead
            
            for i in range(len(annotation.sample)):
                sample = annotation.sample[i]
                symbol = annotation.symbol[i]
                
                start = max(0, sample - SEGMENT_SAMPLES//2)
                end = min(len(ecg_lead), sample + SEGMENT_SAMPLES//2)
                
                if end - start == SEGMENT_SAMPLES:
                    segment = ecg_lead[start:end]
                    segment = (segment - np.mean(segment)) / np.std(segment)
                    
                    feat = extract_features(segment)
                    
                    if symbol in ['N', 'L', 'R', 'e', 'j']:  # Normal beats
                        labels.append(0)
                        features.append(feat)
                    elif symbol in ['V', 'E', 'Q', 'A', 'a', 'J', 'S']:  # CAD beats
                        labels.append(1)
                        features.append(feat)
        except Exception as e:
            print(f"Error processing record {record_id}: {str(e)}")
            continue
    
    if len(features) == 0:
        raise ValueError("No valid ECG segments found in the dataset")
    
    print(f"\nSuccessfully loaded {len(features)} ECG segments")
    print(f"Feature vector length: {len(features[0])}")
    print(f"Class distribution: Normal={labels.count(0)}, CAD={labels.count(1)}")
    
    return np.array(features), np.array(labels)

def preprocess_data(X, Y):
    """Prepare data for modeling"""
    print("\n" + "="*50)
    print("Preprocessing Data")
    print("="*50)
    
    # Convert to DataFrame for better visualization
    feature_df = pd.DataFrame(X)
    feature_df['target'] = Y
    
    print("\nFeature Summary Statistics:")
    print(feature_df.describe())
    
    print("\nClass Distribution:")
    print(feature_df['target'].value_counts())
    
    return X, Y

def train_and_evaluate(X, Y):
    """Train and evaluate the ECG classification model"""
    print("\n" + "="*50)
    print("Training Model")
    print("="*50)
    
    # Split data
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.25, random_state=42, stratify=Y
    )
    print(f"\nTrain/test split: {X_train.shape[0]}/{X_test.shape[0]} samples")
    
    # Create pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.95)),
        ('classifier', RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        ))
    ])
    
    print("\nModel Pipeline:")
    print(pipeline)
    
    print("\nTraining model...")
    pipeline.fit(X_train, Y_train)
    print("Training completed")
    
    # Evaluate
    print("\n" + "="*50)
    print("Model Evaluation")
    print("="*50)
    
    for name, data, actual in [('Train', X_train, Y_train), ('Test', X_test, Y_test)]:
        pred = pipeline.predict(data)
        proba = pipeline.predict_proba(data)[:, 1]
        
        print(f"\n{name} Set Performance:")
        print(f"Accuracy: {accuracy_score(actual, pred):.4f}")
        print(f"AUC-ROC: {roc_auc_score(actual, proba):.4f}")
        print("\nClassification Report:")
        print(classification_report(actual, pred, target_names=CLASSES))
    
    # Confusion matrix visualization
    plt.figure(figsize=(8, 6))
    conf_matrix = confusion_matrix(Y_test, pipeline.predict(X_test))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('ECG Classification Confusion Matrix (Test Set)')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()
    
    return pipeline

def save_artifacts(model):
    """Save model artifacts"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs('model_artifacts', exist_ok=True)
    
    artifact_path = f'model_artifacts/ecg_model_{timestamp}.pkl'
    joblib.dump(model, artifact_path)
    
    print(f"\nModel saved to: {artifact_path}")
    return artifact_path

def main():
    try:
        print("Starting ECG CAD Detection Model Training")
        
        # Pipeline
        X, Y = load_and_validate_data()
        X, Y = preprocess_data(X, Y)
        model = train_and_evaluate(X, Y)
        model_path = save_artifacts(model)
        
        print("\nTraining completed successfully!")
        print(f"\nModel path for prediction: {model_path}")
        
    except Exception as e:
        print(f"\nError in training pipeline: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    SEGMENT_SAMPLES = SEGMENT_LENGTH * FS
    main()
