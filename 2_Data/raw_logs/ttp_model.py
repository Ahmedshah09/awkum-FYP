import pandas as pd
import numpy as np
import joblib
import pickle
import os

# TensorFlow / Keras (The Brains)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding, SpatialDropout1D, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# Sklearn (The Helpers)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

# --- CONFIGURATION ---
DATA_FILE = '.unified_ttp_dataset' # Created by preprocessing.py
MODEL_FILE = '../models/ttp_lstm_model.h5'
TOKENIZER_FILE = '../models/ttp_tokenizer.pkl'
ENCODER_FILE = '../models/ttp_encoder.pkl'

# Hyperparameters
MAX_NB_WORDS = 5000      # Vocabulary size
MAX_SEQUENCE_LENGTH = 100 # How long a command can be
EMBEDDING_DIM = 128      # Vector richness

def train_ttp_model():
    print("🕵️  INITIALIZING TTP DETECTIVE (LSTM)...")
    
    # 1. Load Data
    if not os.path.exists(DATA_FILE):
        print(f"❌ Error: {DATA_FILE} not found. Run preprocessing.py first!")
        return

    df = pd.read_csv(DATA_FILE)
    df.fillna('', inplace=True)
    
    print(f"   - Loaded {len(df)} honeypot events.")

    # 2. Text Engineering
    # We combine the "message" (system log) and "payload" (hacker command)
    # This gives the LSTM the full context.
    df['feature_text'] = df['raw_message'].astype(str) + " " + df['payload_cmd'].astype(str)
    
    # Filter: We only want to classify specific attacks, not 'Other' noise if possible
    # But for now, we train on everything to handle all cases.
    X_text = df['feature_text'].values
    y_labels = df['ttp_label'].values

    # 3. Tokenization (Text -> Numbers)
    print("   - Tokenizing hacker commands...")
    tokenizer = Tokenizer(num_words=MAX_NB_WORDS, filters='!"#$%&()*+,-./:;<=>?@[\]^_`{|}~', lower=True)
    tokenizer.fit_on_texts(X_text)
    
    X = tokenizer.texts_to_sequences(X_text)
    X = pad_sequences(X, maxlen=MAX_SEQUENCE_LENGTH)
    
    # 4. Label Encoding (Target -> Numbers)
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_labels)
    y = to_categorical(y) # One-hot encode for Deep Learning
    
    # 5. Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 6. Build LSTM Architecture
    print("🧠 BUILDING NEURAL NETWORK...")
    model = Sequential()
    
    # Embedding: Understands that 'wget' and 'curl' are similar
    model.add(Embedding(MAX_NB_WORDS, EMBEDDING_DIM, input_length=X.shape[1]))
    
    # SpatialDropout: Drops entire 1D feature maps instead of individual elements
    model.add(SpatialDropout1D(0.2))
    
    # Bidirectional LSTM: Reads command Left-to-Right AND Right-to-Left
    # Example: Understands context of "-rf" in "rm -rf /"
    model.add(Bidirectional(LSTM(100, dropout=0.2, recurrent_dropout=0.2)))
    
    # Output Layer
    model.add(Dense(y.shape[1], activation='softmax'))
    
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    # 7. Train
    print("🔥 TRAINING STARTED (This may take a moment)...")
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    
    history = model.fit(X_train, y_train, 
                        epochs=10, 
                        batch_size=64, 
                        validation_split=0.1,
                        callbacks=[early_stop])
    
    # 8. Evaluation
    print("\n✅ EVALUATION:")
    accr = model.evaluate(X_test, y_test)
    print(f'   Test Set Accuracy: {accr[1]*100:.2f}%')
    
    # detailed report
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_test_classes = np.argmax(y_test, axis=1)
    
    print("\nCLASSIFICATION REPORT:")
    print(classification_report(y_test_classes, y_pred_classes, target_names=encoder.classes_))

    # 9. Save Artifacts
    if not os.path.exists('../models'):
        os.makedirs('../models')
        
    model.save(MODEL_FILE)
    with open(TOKENIZER_FILE, 'wb') as f:
        pickle.dump(tokenizer, f)
    with open(ENCODER_FILE, 'wb') as f:
        pickle.dump(encoder, f)
        
    print(f"📦 TTP Model saved to {MODEL_FILE}")

if __name__ == '__main__':
    train_ttp_model()