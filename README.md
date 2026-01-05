# 📰 Fake News Detection System

A machine learning-based system to detect fake news articles using **Natural Language Processing (NLP)** and **Logistic Regression**. This project includes a clean, modular codebase and an interactive **Streamlit web application** for real-time predictions.

---

## 🎯 Project Objective

The goal of this project is to build an automated system that can classify news articles as **Fake** or **Real** based on their textual content. The system uses traditional machine learning techniques rather than deep learning, making it efficient and easy to deploy.

---

## 📊 Dataset

The project uses two CSV files:
- **True.csv**: Contains verified real news articles
- **Fake.csv**: Contains verified fake news articles

### Labels:
- `0` → Fake News
- `1` → Real News

> **Note:** The dataset files (`True.csv` and `Fake.csv`) must be placed in the `data/` directory. These can be obtained from [Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) or similar sources.

---

## 🛠️ Machine Learning Approach

### Text Preprocessing:
- Lowercase conversion
- URL removal
- Punctuation and special character removal
- English stopword removal (using NLTK)
- Number removal (optional)

### Feature Extraction:
- **TF-IDF (Term Frequency-Inverse Document Frequency)** vectorization
- Maximum features: 5000
- N-grams: Unigrams and Bigrams

### Model:
- **Primary Model**: Logistic Regression (max_iter=1000)
- **Comparison Model**: Multinomial Naive Bayes (optional)

### Evaluation Metrics:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

## 📁 Project Structure

```
fake_news_detection/
│
├── data/
│   ├── True.csv              # Real news dataset (user-provided)
│   └── Fake.csv              # Fake news dataset (user-provided)
│
├── model/
│   ├── fake_news_model.pkl   # Trained Logistic Regression model
│   └── tfidf_vectorizer.pkl  # Fitted TF-IDF vectorizer
│
├── src/
│   ├── merge_dataset.py      # Optional: Merge datasets into news.csv
│   ├── preprocess.py         # Text preprocessing utilities
│   ├── train_model.py        # Model training script (loads datasets directly)
│   └── evaluate.py           # Model evaluation script
│
├── app.py                    # Streamlit web application
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation (this file)
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   cd fake_news_detection
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - **Windows**:
     ```bash
     venv\Scripts\activate
     ```
   - **macOS/Linux**:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Download NLTK stopwords** (first-time setup):
   ```python
   python -c "import nltk; nltk.download('stopwords')"
   ```

---

## 📥 Dataset Setup

1. Download the **True.csv** and **Fake.csv** files from [Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
2. Place them in the `data/` directory
3. The files should be named exactly:
   - `data/True.csv`
   - `data/Fake.csv`

**Note:** The training script will automatically load and merge these files in memory. No separate merge step is required.

---

## 🏃‍♂️ Running the Project

### Step 1: Train the Model

Train the Logistic Regression model (it will automatically load and merge the datasets):

```bash
python src/train_model.py
```

This will:
- Load True.csv and Fake.csv from the data folder
- Merge and preprocess the text data
- Create TF-IDF features
- Train Logistic Regression and Naive Bayes models
- Save the trained model and vectorizer to `model/` directory
- Display training accuracy and metrics

**Expected training time**: 1-3 minutes (depending on dataset size)

---

### Step 2: Evaluate the Model

Evaluate the trained model on test data:

```bash
python src/evaluate.py
```

This will display:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- Sample predictions with confidence scores

---

### Step 3: Launch the Web Application

Start the Streamlit web app:

```bash
streamlit run app.py
```

The application will open in your default web browser (typically at `http://localhost:8501`).

---

## 🌐 Using the Web Application

1. **Enter or paste** a news article in the text area
2. Click **"🔍 Analyze News"** button
3. View the prediction:
   - **🟢 Green**: Real News
   - **🔴 Red**: Fake News
4. Check the **confidence score** for prediction reliability

### Features:
- Real-time prediction
- Color-coded results
- Confidence percentage
- Clean and intuitive UI
- Tips and usage guide in sidebar

---

## 📦 Dependencies

The project uses the following Python libraries:

- **pandas** (2.0.3): Data manipulation
- **numpy** (1.24.3): Numerical operations
- **scikit-learn** (1.3.0): Machine learning algorithms
- **nltk** (3.8.1): Natural language processing
- **streamlit** (1.28.0): Web application framework
- **joblib** (1.3.2): Model serialization

All dependencies are listed in `requirements.txt`.

---

## 📈 Model Performance

The model typically achieves:
- **Accuracy**: ~94-98% (depending on dataset)
- **Precision**: ~95%
- **Recall**: ~94%
- **F1-Score**: ~94%

Performance may vary based on:
- Dataset quality
- Preprocessing parameters
- Feature extraction settings

---

## 🔧 Customization

### Adjust TF-IDF Features

Edit `src/train_model.py`:
```python
vectorizer = TfidfVectorizer(
    max_features=5000,  # Change this value
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.9
)
```

### Change Model Parameters

Edit `src/train_model.py`:
```python
model = LogisticRegression(
    max_iter=1000,  # Increase if convergence warning appears
    C=1.0,          # Regularization strength
    random_state=42
)
```

---

## 🐛 Troubleshooting

### Issue: "Model files not found"
**Solution**: Run `python src/train_model.py` first to train and save the model.

### Issue: "NLTK stopwords not found"
**Solution**: Run `python -c "import nltk; nltk.download('stopwords')"`

### Issue: Model training takes too long
**Solution**: Reduce `max_features` in TF-IDF vectorizer or use a smaller dataset sample.

---

## 📝 Important Notes

1. **No Deep Learning**: This project uses traditional ML (Logistic Regression), not neural networks or transformers
2. **Data Leakage Prevention**: Train/test splits use the same `random_state=42` across all scripts
3. **Modular Design**: Each component (preprocessing, training, evaluation) is in a separate file
4. **Production Ready**: Includes model persistence, error handling, and clean code structure

---

## ⚠️ Disclaimer

This is a machine learning model and may not be 100% accurate. Always verify important news from multiple credible sources before making judgments or sharing information.

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests

---

## 📄 License

This project is open-source and available for educational purposes.

---

## 👨‍💻 Author

Built as a demonstration of traditional machine learning techniques for NLP tasks.

---

## 🙏 Acknowledgments

- Dataset source: Kaggle
- Libraries: Scikit-learn, NLTK, Streamlit
- Inspiration: Fighting misinformation with AI

---

**Happy Detecting! 📰✨**
