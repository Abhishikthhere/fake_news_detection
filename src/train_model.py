"""
train_model.py
--------------
Train a Logistic Regression model for fake news detection.
Steps:
1. Load and preprocess data
2. Extract features using TF-IDF
3. Split data into train/test sets
4. Train Logistic Regression model
5. Optional: Train Naive Bayes for comparison
6. Save model and vectorizer
"""

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import sys

# Add parent directory to path to import preprocess module
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.preprocess import clean_text

def load_and_preprocess_data():
    """
    Load True.csv and Fake.csv directly and apply preprocessing.
    
    Returns:
        X (pd.Series): Preprocessed text data
        y (pd.Series): Labels
    """
    # Define data paths
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    true_file = os.path.join(data_dir, 'True.csv')
    fake_file = os.path.join(data_dir, 'Fake.csv')
    
    # Check if files exist
    if not os.path.exists(true_file):
        raise FileNotFoundError(f"True.csv not found at {true_file}")
    if not os.path.exists(fake_file):
        raise FileNotFoundError(f"Fake.csv not found at {fake_file}")
    
    print("Loading True.csv...")
    df_true = pd.read_csv(true_file)
    df_true['label'] = 1  # Real news
    
    print("Loading Fake.csv...")
    df_fake = pd.read_csv(fake_file)
    df_fake['label'] = 0  # Fake news
    
    # Handle different column naming (combine title and text if needed)
    for df in [df_true, df_fake]:
        if 'text' not in df.columns:
            if 'title' in df.columns and 'subject' in df.columns:
                df['text'] = df['title'] + " " + df['subject']
            elif 'title' in df.columns:
                df['text'] = df['title']
    
    # Keep only text and label columns
    df_true = df_true[['text', 'label']]
    df_fake = df_fake[['text', 'label']]
    
    # Merge datasets
    print("Merging datasets...")
    df = pd.concat([df_true, df_fake], ignore_index=True)
    
    # Shuffle data
    print("Shuffling data...")
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Remove missing values
    df = df.dropna()
    
    print(f"\nDataset loaded: {len(df)} samples")
    print(f"Real news: {len(df[df['label'] == 1])}")
    print(f"Fake news: {len(df[df['label'] == 0])}")
    
    # Preprocess text
    print("\nPreprocessing text...")
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # Remove empty texts after preprocessing
    df = df[df['cleaned_text'].str.len() > 0]
    
    print(f"Samples after preprocessing: {len(df)}")
    
    return df['cleaned_text'], df['label']

def create_tfidf_features(X_train, X_test, max_features=5000):
    """
    Create TF-IDF features from text data.
    
    Args:
        X_train: Training text data
        X_test: Test text data
        max_features: Maximum number of features to extract
        
    Returns:
        X_train_tfidf: TF-IDF features for training
        X_test_tfidf: TF-IDF features for testing
        vectorizer: Fitted TF-IDF vectorizer
    """
    print(f"\nCreating TF-IDF features (max_features={max_features})...")
    
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),  # Unigrams and bigrams
        min_df=2,  # Ignore terms that appear in less than 2 documents
        max_df=0.9  # Ignore terms that appear in more than 90% of documents
    )
    
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print(f"Feature matrix shape: {X_train_tfidf.shape}")
    
    return X_train_tfidf, X_test_tfidf, vectorizer

def train_logistic_regression(X_train, y_train, X_test, y_test):
    """
    Train Logistic Regression model.
    
    Returns:
        model: Trained Logistic Regression model
    """
    print("\n" + "="*60)
    print("Training Logistic Regression...")
    print("="*60)
    
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        solver='liblinear',
        C=1.0
    )
    
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print(f"TN: {cm[0][0]}, FP: {cm[0][1]}")
    print(f"FN: {cm[1][0]}, TP: {cm[1][1]}")
    
    return model

def train_naive_bayes(X_train, y_train, X_test, y_test):
    """
    Train Multinomial Naive Bayes model (optional comparison).
    
    Returns:
        model: Trained Naive Bayes model
    """
    print("\n" + "="*60)
    print("Training Multinomial Naive Bayes (for comparison)...")
    print("="*60)
    
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    return model

def save_model_and_vectorizer(model, vectorizer):
    """
    Save trained model and vectorizer to disk.
    """
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model')
    
    # Create model directory if it doesn't exist
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, 'fake_news_model.pkl')
    vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')
    
    print(f"\nSaving model to {model_path}...")
    joblib.dump(model, model_path)
    
    print(f"Saving vectorizer to {vectorizer_path}...")
    joblib.dump(vectorizer, vectorizer_path)
    
    print("\nModel and vectorizer saved successfully!")

def main():
    """
    Main training pipeline.
    """
    print("="*60)
    print("FAKE NEWS DETECTION - MODEL TRAINING")
    print("="*60)
    
    # Load and preprocess data
    X, y = load_and_preprocess_data()
    
    # Split data (80/20 train/test)
    print("\nSplitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42,
        stratify=y  # Maintain class distribution
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create TF-IDF features
    X_train_tfidf, X_test_tfidf, vectorizer = create_tfidf_features(
        X_train, X_test, max_features=5000
    )
    
    # Train Logistic Regression (primary model)
    lr_model = train_logistic_regression(X_train_tfidf, y_train, X_test_tfidf, y_test)
    
    # Train Naive Bayes (optional comparison)
    print("\n")
    nb_model = train_naive_bayes(X_train_tfidf, y_train, X_test_tfidf, y_test)
    
    # Save the Logistic Regression model (primary) and vectorizer
    save_model_and_vectorizer(lr_model, vectorizer)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)

if __name__ == "__main__":
    main()
