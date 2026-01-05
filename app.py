"""
app.py
------
Streamlit web application for Fake News Detection.
Features:
- Text input area for news articles
- Real-time prediction
- Color-coded results (Green for Real, Red for Fake)
- Confidence score display
"""

import streamlit as st
import joblib
import os
import sys

# Add src directory to path
sys.path.append(os.path.dirname(__file__))
from src.preprocess import clean_text

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .fake-news {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 20px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .real-news {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
        padding: 20px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .confidence-score {
        font-size: 1.5rem;
        font-weight: bold;
        margin-top: 10px;
    }
    .stTextArea textarea {
        font-size: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_vectorizer():
    """
    Load the trained model and vectorizer.
    Cached to avoid reloading on every interaction.
    """
    try:
        model_dir = os.path.join(os.path.dirname(__file__), 'model')
        model_path = os.path.join(model_dir, 'fake_news_model.pkl')
        vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')
        
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        
        return model, vectorizer
    except FileNotFoundError:
        st.error("❌ Model files not found! Please train the model first by running `python src/train_model.py`")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        st.stop()

def predict_news(text, model, vectorizer):
    """
    Predict whether news is fake or real.
    
    Args:
        text: Input news text
        model: Trained model
        vectorizer: TF-IDF vectorizer
        
    Returns:
        prediction: 0 (Fake) or 1 (Real)
        confidence: Confidence score (probability)
    """
    # Preprocess text
    cleaned_text = clean_text(text)
    
    if not cleaned_text:
        return None, None
    
    # Vectorize
    text_tfidf = vectorizer.transform([cleaned_text])
    
    # Predict
    prediction = model.predict(text_tfidf)[0]
    confidence = model.predict_proba(text_tfidf)[0]
    
    return prediction, confidence

def main():
    """
    Main Streamlit application.
    """
    # Header
    st.markdown('<div class="main-header">📰 Fake News Detector</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Detect fake news using AI-powered text analysis</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This application uses **Machine Learning** to detect fake news articles.
        
        **How it works:**
        1. Enter news article text
        2. Click "🔍 Analyze News"
        3. Get instant results with confidence score
        
        **Model Details:**
        - Algorithm: Logistic Regression
        - Features: TF-IDF (5000 features)
        - Preprocessing: Text cleaning, stopword removal
        """)
        
        st.header("📊 Legend")
        st.markdown("""
        - 🟢 **Green**: Real News
        - 🔴 **Red**: Fake News
        """)
        
        st.header("💡 Tips")
        st.markdown("""
        - Paste complete articles for better accuracy
        - Minimum 50 characters recommended
        - The model analyzes content, not source
        """)
    
    # Load model
    model, vectorizer = load_model_and_vectorizer()
    
    # Main content area
    st.markdown("---")
    
    # Text input
    news_text = st.text_area(
        "📝 Enter News Article:",
        height=250,
        placeholder="Paste the news article text here...",
        help="Enter the complete news article text for analysis"
    )
    
    # Create two columns for buttons
    col1, col2, col3 = st.columns([1, 1, 4])
    
    with col1:
        analyze_button = st.button("🔍 Analyze News", type="primary", use_container_width=True)
    
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    # Clear functionality
    if clear_button:
        st.rerun()
    
    # Prediction
    if analyze_button:
        if not news_text or len(news_text.strip()) < 10:
            st.warning("⚠️ Please enter a valid news article (at least 10 characters)")
        else:
            with st.spinner("🔄 Analyzing..."):
                prediction, confidence = predict_news(news_text, model, vectorizer)
                
                if prediction is None:
                    st.error("❌ Unable to process the text. Please try with different content.")
                else:
                    st.markdown("---")
                    st.subheader("📊 Analysis Results")
                    
                    # Display result based on prediction
                    if prediction == 0:
                        # Fake News
                        st.markdown(f"""
                        <div class="fake-news">
                            <h2 style="color: #f44336; margin: 0;">🔴 FAKE NEWS DETECTED</h2>
                            <p style="font-size: 1.1rem; margin-top: 10px;">
                                This article appears to be <strong>misleading or false</strong>.
                            </p>
                            <div class="confidence-score" style="color: #f44336;">
                                Confidence: {confidence[0] * 100:.2f}%
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.info("💡 **Tip:** Always verify news from multiple credible sources before sharing.")
                        
                    else:
                        # Real News
                        st.markdown(f"""
                        <div class="real-news">
                            <h2 style="color: #4caf50; margin: 0;">🟢 REAL NEWS</h2>
                            <p style="font-size: 1.1rem; margin-top: 10px;">
                                This article appears to be <strong>legitimate and credible</strong>.
                            </p>
                            <div class="confidence-score" style="color: #4caf50;">
                                Confidence: {confidence[1] * 100:.2f}%
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.success("✅ The content seems reliable, but critical thinking is always encouraged!")
                    
                    # Confidence breakdown
                    st.markdown("---")
                    st.subheader("📈 Confidence Breakdown")
                    
                    col_fake, col_real = st.columns(2)
                    
                    with col_fake:
                        st.metric(
                            label="Fake News Probability",
                            value=f"{confidence[0] * 100:.2f}%",
                            delta=None
                        )
                    
                    with col_real:
                        st.metric(
                            label="Real News Probability",
                            value=f"{confidence[1] * 100:.2f}%",
                            delta=None
                        )
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; color: #666; padding: 20px;">
            <p>⚠️ <strong>Disclaimer:</strong> This is a machine learning model and may not be 100% accurate. 
            Always verify important news from multiple credible sources.</p>
            <p style="margin-top: 10px;">Built with ❤️ using Streamlit and Scikit-learn</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
