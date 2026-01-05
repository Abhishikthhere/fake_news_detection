"""
evaluate.py
-----------
Evaluate the trained model on test data.
Loads saved model and vectorizer, and displays comprehensive metrics.
"""

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    classification_report, 
    confusion_matrix
)
import sys

# Add parent directory to path to import preprocess module
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.preprocess import clean_text

def load_model_and_vectorizer():
    """
    Load saved model and vectorizer from disk.
    
    Returns:
        model: Trained model
        vectorizer: Fitted TF-IDF vectorizer
    """
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model')
    model_path = os.path.join(model_dir, 'fake_news_model.pkl')
    vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Please run train_model.py first."
        )
    
    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(
            f"Vectorizer not found at {vectorizer_path}. "
            "Please run train_model.py first."
        )
    
    print("Loading model and vectorizer...")
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    
    print("Model and vectorizer loaded successfully!")
    return model, vectorizer

def load_test_data():
    """
    Load True.csv and Fake.csv directly and prepare test data.
    Note: Uses the same train/test split as training to ensure no data leakage.
    
    Returns:
        X_test: Test text data
        y_test: Test labels
    """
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
    
    # Handle different column naming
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
    
    # Shuffle data (same random state as training)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Remove missing values
    df = df.dropna()
    
    # Preprocess text
    print("Preprocessing text...")
    df['cleaned_text'] = df['text'].apply(clean_text)
    df = df[df['cleaned_text'].str.len() > 0]
    
    # Split with same random state as training
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], 
        df['label'], 
        test_size=0.2, 
        random_state=42,
        stratify=df['label']
    )
    
    print(f"Test samples: {len(X_test)}")
    return X_test, y_test

def evaluate_model(model, vectorizer, X_test, y_test):
    """
    Evaluate model performance on test data.
    """
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Transform test data
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Make predictions
    y_pred = model.predict(X_test_tfidf)
    y_pred_proba = model.predict_proba(X_test_tfidf)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    # Display metrics
    print(f"\n{'Metric':<15} {'Score':<10}")
    print("-" * 25)
    print(f"{'Accuracy':<15} {accuracy:.4f}")
    print(f"{'Precision':<15} {precision:.4f}")
    print(f"{'Recall':<15} {recall:.4f}")
    print(f"{'F1-Score':<15} {f1:.4f}")
    
    # Classification report
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_test, y_pred, target_names=['Fake News', 'Real News']))
    
    # Confusion matrix
    print("="*60)
    print("CONFUSION MATRIX")
    print("="*60)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n                Predicted")
    print("              Fake    Real")
    print(f"    Fake    [{cm[0][0]:5d}  {cm[0][1]:5d}]")
    print(f"    Real    [{cm[1][0]:5d}  {cm[1][1]:5d}]")
    print("\nActual")
    
    print(f"\nTrue Negatives (TN):  {cm[0][0]:5d} - Correctly predicted as Fake")
    print(f"False Positives (FP): {cm[0][1]:5d} - Fake predicted as Real")
    print(f"False Negatives (FN): {cm[1][0]:5d} - Real predicted as Fake")
    print(f"True Positives (TP):  {cm[1][1]:5d} - Correctly predicted as Real")
    
    # Additional insights
    print("\n" + "="*60)
    print("ADDITIONAL INSIGHTS")
    print("="*60)
    
    total_correct = cm[0][0] + cm[1][1]
    total_incorrect = cm[0][1] + cm[1][0]
    
    print(f"Total predictions: {len(y_test)}")
    print(f"Correct predictions: {total_correct} ({total_correct/len(y_test)*100:.2f}%)")
    print(f"Incorrect predictions: {total_incorrect} ({total_incorrect/len(y_test)*100:.2f}%)")
    
    # Sample predictions with confidence
    print("\n" + "="*60)
    print("SAMPLE PREDICTIONS")
    print("="*60)
    
    sample_indices = np.random.choice(len(X_test), size=5, replace=False)
    
    for idx in sample_indices:
        text_sample = list(X_test)[idx][:100] + "..."
        actual = "Real" if list(y_test)[idx] == 1 else "Fake"
        predicted = "Real" if y_pred[idx] == 1 else "Fake"
        confidence = y_pred_proba[idx][y_pred[idx]] * 100
        
        print(f"\nText: {text_sample}")
        print(f"Actual: {actual} | Predicted: {predicted} | Confidence: {confidence:.2f}%")

def main():
    """
    Main evaluation pipeline.
    """
    print("="*60)
    print("FAKE NEWS DETECTION - MODEL EVALUATION")
    print("="*60)
    
    # Load model and vectorizer
    model, vectorizer = load_model_and_vectorizer()
    
    # Load test data (ensuring no data leakage)
    X_test, y_test = load_test_data()
    
    # Evaluate model
    evaluate_model(model, vectorizer, X_test, y_test)
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE!")
    print("="*60)

if __name__ == "__main__":
    main()
