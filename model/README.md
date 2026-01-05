# Model Directory

This directory will contain the trained model files after running `train_model.py`:

- **fake_news_model.pkl** - Trained Logistic Regression model
- **tfidf_vectorizer.pkl** - Fitted TF-IDF vectorizer

## Generating the models

Run the following command to train and save the models:

```bash
python src/train_model.py
```

---

**Note:** These files are automatically generated during the training process and are required for the Streamlit app to function.
