"""
merge_dataset.py
-----------------
Merges True.csv and Fake.csv datasets into a single file with labels.
- True news: label = 1
- Fake news: label = 0
"""

import pandas as pd
import os

def merge_datasets():
    """
    Load True.csv and Fake.csv, add labels, merge, shuffle, and save.
    """
    # Define file paths
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    true_file = os.path.join(data_dir, 'True.csv')
    fake_file = os.path.join(data_dir, 'Fake.csv')
    output_file = os.path.join(data_dir, 'news.csv')
    
    # Check if input files exist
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
    
    # Keep only 'text' and 'label' columns
    # Note: Assuming the datasets have a 'text' column. If it's named differently
    # (e.g., 'title', 'content'), adjust accordingly
    if 'text' in df_true.columns:
        df_true = df_true[['text', 'label']]
    else:
        # If 'text' column doesn't exist, combine title and text
        if 'title' in df_true.columns and 'text' in df_true.columns:
            df_true['text'] = df_true['title'] + " " + df_true['text']
        elif 'title' in df_true.columns:
            df_true = df_true.rename(columns={'title': 'text'})
        df_true = df_true[['text', 'label']]
    
    if 'text' in df_fake.columns:
        df_fake = df_fake[['text', 'label']]
    else:
        # If 'text' column doesn't exist, combine title and text
        if 'title' in df_fake.columns and 'text' in df_fake.columns:
            df_fake['text'] = df_fake['title'] + " " + df_fake['text']
        elif 'title' in df_fake.columns:
            df_fake = df_fake.rename(columns={'title': 'text'})
        df_fake = df_fake[['text', 'label']]
    
    # Merge datasets
    print("Merging datasets...")
    df_merged = pd.concat([df_true, df_fake], ignore_index=True)
    
    # Shuffle the data
    print("Shuffling data...")
    df_merged = df_merged.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Remove any rows with missing values
    df_merged = df_merged.dropna()
    
    # Save merged dataset
    print(f"Saving merged dataset to {output_file}...")
    df_merged.to_csv(output_file, index=False)
    
    print(f"\nDataset merged successfully!")
    print(f"Total samples: {len(df_merged)}")
    print(f"Real news: {len(df_merged[df_merged['label'] == 1])}")
    print(f"Fake news: {len(df_merged[df_merged['label'] == 0])}")

if __name__ == "__main__":
    merge_datasets()
