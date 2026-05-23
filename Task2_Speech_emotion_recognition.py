import os
import zipfile
import requests
import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.utils import to_categorical
import warnings

warnings.filterwarnings('ignore')

def download_dataset(url, zip_path, extract_path):
    """Download and extract the dataset if not already present."""
    if not os.path.exists(extract_path):
        print(f"Dataset not found. Downloading from {url}...")
        response = requests.get(url, stream=True)
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        print(f"Extracting {zip_path} to {extract_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        os.remove(zip_path)
        print("Download and extraction complete.")
    else:
        print("Dataset directory already exists.")

def extract_mfcc(file_path, max_pad_len=130):
    """Extracts 2D MFCC features, ensuring uniform time dimension via padding."""
    try:
        # Load exactly 3 seconds of sound at standard rate
        y, sr = librosa.load(file_path, duration=3, offset=0.5)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)

        # Pad or truncate the time frame dimension (axis=1) to ensure strict uniform shapes
        if mfcc.shape[1] < max_pad_len:
            pad_width = max_pad_len - mfcc.shape[1]
            mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')
        else:
            mfcc = mfcc[:, :max_pad_len]

        return mfcc.T # Transpose to get shape: (time_steps, mfcc_features)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def predict_external_audio(file_path, model, scaler, label_encoder):
    """Passes an external human speech file into the pipeline for live emotion identification."""
    if not os.path.exists(file_path):
        print(f"\n[Error] The file path '{file_path}' does not exist. Please check your recording location.")
        return

    print(f"\nAnalyzing live human audio asset: '{file_path}'...")
    features = extract_mfcc(file_path)

    if features is not None:
        # 1. Flatten to apply standard scaler mapping accurately
        time_steps, n_features = features.shape
        features_flat = features.reshape(-1, n_features)
        features_scaled = scaler.transform(features_flat)

        # 2. Reshape back to model configuration input dimensional architecture
        features_model_input = features_scaled.reshape(1, time_steps, n_features)

        # 3. Predict probability distribution array
        probabilities = model.predict(features_model_input, verbose=0)[0]
        predicted_class_idx = np.argmax(probabilities)
        detected_emotion = label_encoder.classes_[predicted_class_idx]
        confidence = probabilities[predicted_class_idx] * 100

        print("\n=============================================")
        print(f" LIVE DETECTION DETECTED EMOTION: {detected_emotion.upper()}")
        print(f" MODEL CONFIDENCE ACCURACY SCORE: {confidence:.2f}%")
        print("=============================================")

        # Display breakdown matrix
        print("\nFull Emotion Confidence Breakdown:")
        for idx, emotion in enumerate(label_encoder.classes_):
            print(f" -> {emotion.ljust(12)}: {probabilities[idx]*100:.2f}%")
    else:
        print("Feature calculation processing error occurred on external file.")


def main():
    data_path = 'ravdess_data'
    dataset_url = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
    zip_file = "ravdess.zip"

    download_dataset(dataset_url, zip_file, data_path)

    emotion_map = {
        '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
        '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
    }

    print("\nStep 1: Extracting 2D MFCC features from audio sequences...")
    features = []
    labels = []

    for root, dirs, files in os.walk(data_path):
        for file_name in files:
            if file_name.endswith('.wav'):
                file_path = os.path.join(root, file_name)
                parts = file_name.split('-')
                if len(parts) >= 3:
                    emotion = emotion_map.get(parts[2])
                    if emotion:
                        mfcc = extract_mfcc(file_path)
                        if mfcc is not None:
                            features.append(mfcc)
                            labels.append(emotion)

                if len(features) % 200 == 0 and len(features) > 0:
                    print(f"Processed {len(features)} files...")

    features = np.array(features)
    labels = np.array(labels)
    print(f"Total files processed into tensor: {len(features)}")

    # 2. Preprocessing
    print("\nStep 2: Transforming datasets to deep learning feature states...")
    le = LabelEncoder()
    y = le.fit_transform(labels)
    y_cat = to_categorical(y)

    X_train, X_test, y_train, y_test = train_test_split(features, y_cat, test_size=0.2, random_state=42)

    # Scale across time frames smoothly using a flattened operational state fit
    scaler = StandardScaler()
    X_train_shape = X_train.shape
    X_test_shape = X_test.shape

    X_train = scaler.fit_transform(X_train.reshape(-1, X_train_shape[2])).reshape(X_train_shape)
    X_test = scaler.transform(X_test.reshape(-1, X_test_shape[2])).reshape(X_test_shape)

    # 3. Model Building & Training
    print("\nStep 3: Building and training 1D Temporal CNN model configuration...")
    model = Sequential([
        Conv1D(64, kernel_size=5, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),
        Conv1D(128, kernel_size=5, activation='relu'),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.4),
        Dense(len(le.classes_), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(X_train, y_train, epochs=40, batch_size=64,
                        validation_data=(X_test, y_test), verbose=1)

    # 4. Diagnostics Output Generation
    print("\nStep 4: Compiling evaluation analytics metrics calculations...")
    y_pred = np.argmax(model.predict(X_test), axis=1)
    y_true = np.argmax(y_test, axis=1)

    print("\nClassification Report Validation Performance Matrix:")
    print(classification_report(y_true, y_pred, target_names=le.classes_))

    # =========================================================================
    # 5. LIVE VERIFICATION SPACE
    # =========================================================================
    print("\n" + "="*60)
    print("LIVE AUDIO DETECTION SANDBOX ACTIVE")
    print("="*60)
    print("Instructions to verify if it works on a real human voice:")
    print("1. Record your voice using a phone or computer mic saying something.")
    print("2. Try expressing a clear emotion like anger, sadness, or joy.")
    print("3. Export it as a standard .wav file (e.g., 'my_voice_happy.wav').")
    print("4. Drop it into this script's execution folder path.")
    print("="*60)

    while True:
        user_file = input("\nEnter the file path to your custom .wav file (or type 'exit' to quit): ").strip()
        if user_file.lower() == 'exit':
            print("Exiting live human testing mode framework pipeline.")
            break
        predict_external_audio(user_file, model, scaler, le)

if __name__ == "__main__":
    main()