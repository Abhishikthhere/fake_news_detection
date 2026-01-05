"""
preprocess.py
-------------
Text preprocessing utilities for cleaning news articles.
Functions:
- Lowercase conversion
- URL removal
- Punctuation and special character removal
- English stopword removal
"""

import re
import string
import nltk
from nltk.corpus import stopwords

# Download required NLTK data (if not already downloaded)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Load English stopwords
STOP_WORDS = set(stopwords.words('english'))

def clean_text(text):
    """
    Clean and preprocess text data.
    
    Args:
        text (str): Raw text to be cleaned
        
    Returns:
        str: Cleaned text
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove mentions and hashtags (social media artifacts)
    text = re.sub(r'@\w+|#\w+', '', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove numbers (optional - comment out if you want to keep numbers)
    text = re.sub(r'\d+', '', text)
    
    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in STOP_WORDS and len(word) > 2]
    
    # Join words back into a single string
    cleaned_text = ' '.join(words)
    
    return cleaned_text

def preprocess_batch(texts):
    """
    Preprocess a batch of texts.
    
    Args:
        texts (list or pd.Series): Collection of texts to preprocess
        
    Returns:
        list: List of cleaned texts
    """
    return [clean_text(text) for text in texts]

if __name__ == "__main__":
    # Test the preprocessing function
    sample_text = """
    Breaking News! Visit https://example.com for more information.
    This is a TEST article with some PUNCTUATION!!! and numbers 12345.
    Email us at contact@news.com #FakeNews @NewsAgency
    """
    
    print("Original text:")
    print(sample_text)
    print("\n" + "="*50 + "\n")
    print("Cleaned text:")
    print(clean_text(sample_text))
