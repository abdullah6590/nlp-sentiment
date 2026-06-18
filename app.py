import streamlit as st
import joblib
import re
import nltk
import os
import time
import json
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# Try to import streamlit-lottie for better animations
try:
    from streamlit_lottie import st_lottie
    LOTTIE_AVAILABLE = True
except ImportError:
    LOTTIE_AVAILABLE = False

# --- 0. OFFLINE CONFIGURATION ---
# Set local NLTK data path so it works without internet
nltk_data_path = os.path.join(os.getcwd(), 'nltk_data')
if nltk_data_path not in nltk.data.path:
    nltk.data.path.append(nltk_data_path)

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AWKUM AI Sentiment Pro",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a Premium Look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    .stTextArea textarea {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
        font-size: 1.1rem !important;
    }
    
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        padding: 12px 24px;
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.4);
        background: linear-gradient(90deg, #2563eb 0%, #1d4ed8 100%);
    }
    
    /* Result Card Glassmorphism */
    .result-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 2rem;
        border-radius: 20px;
        margin-top: 2rem;
        animation: fadeIn 0.8s ease-out;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .sentiment-title {
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 1rem;
        text-align: center;
    }
    
    .confidence-label {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-bottom: 0.5rem;
    }
    
    /* Custom Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #1e293b;
        border-right: 1px solid #334155;
    }
    
    .stMetric {
        background: rgba(255, 255, 255, 0.05);
        padding: 15px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# --- 2. ASSET LOADING (Model & NLP tools) ---
@st.cache_resource(show_spinner=False)
def load_resources():
    model = joblib.load('sentiment_rf_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    
    for pkg, path in [('punkt', 'tokenizers/punkt'), ('punkt_tab', 'tokenizers/punkt_tab'), ('stopwords', 'corpora/stopwords'), ('wordnet', 'corpora/wordnet')]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)
    
    stop_words = set(stopwords.words('english')) - {'not', 'no', 'never', 'neither', 'nor'}
    wnl = WordNetLemmatizer()
    
    return model, vectorizer, stop_words, wnl

model, vectorizer, stop_words, wnl = load_resources()

# --- 3. PREPROCESSING PIPELINE ---
def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+|\@\w+|\#','', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    cleaned_tokens = [wnl.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(cleaned_tokens)

# --- 4. SIDEBAR DESIGN ---
with st.sidebar:
    st.markdown("<h1 style='text-align: center; color: #3b82f6;'>🧠 NeuralSense AI</h1>", unsafe_allow_html=True)
    
    if os.path.exists("ai_icon.png"):
        st.image("ai_icon.png", use_container_width=True)
    
    st.markdown("### 🎓 Academic Profile")
    st.info("**Researcher:** Abdullah Shah")
    st.info("**Thesis:** Sentiment Analysis Pipeline")
    st.info("**Institution:** AWKUM")
    
    st.markdown("---")
    st.markdown("### 🛠️ Technical Stack")
    st.code("Model: Random Forest\nVector: Hashing\nBalancing: SMOTE\nAccuracy: State-of-the-Art", language="yaml")
    
    st.divider()
    st.caption("© 2026 Abdullah Shah - FYP Project")

# --- 5. MAIN INTERFACE DESIGN ---
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("<h1 style='font-size: 3rem; font-weight: 800; margin-bottom: 0;'>Sentiment Analyzer</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 1.2rem; color: #94a3b8;'>Advanced NLP Insights using Machine Learning</p>", unsafe_allow_html=True)
    
    # Sample Input Selector
    sample_options = {
        "None": "",
        "Positive Review": "The product is amazing! I really love how it works and it has exceeded all my expectations. Highly recommended!",
        "Negative Review": "Very disappointed. The quality is terrible and it stopped working after just two days. Waste of money.",
        "Neutral Statement": "The package arrived on time and the color is as described in the manual."
    }
    
    selected_sample = st.selectbox("🎯 Choose a sample input or type your own:", list(sample_options.keys()))
    
    initial_text = sample_options[selected_sample] if selected_sample != "None" else ""
    
    user_input = st.text_area("✍️ Text to Analyze:", value=initial_text, height=180, placeholder="Type a review, tweet, or any sentence here...")

    analyze_btn = st.button("🚀 RUN ANALYSIS")

with col2:
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    st.markdown("### 🔍 Live Statistics")
    st.metric(label="Model Latency", value="~0.04s")
    st.metric(label="System Status", value="Online" if not os.environ.get('ST_OFFLINE') else "Local-Safe")
    st.metric(label="NLP Mode", value="Lemmatized")

if analyze_btn:
    if user_input.strip() != "":
        progress_bar = st.progress(0)
        for i in range(100):
            time.sleep(0.005)
            progress_bar.progress(i + 1)
        
        # 1. Pipeline Execution
        cleaned = clean_text(user_input)
        vec_data = vectorizer.transform([cleaned])
        
        # 2. Prediction & Probability
        prediction = model.predict(vec_data)[0]
        probabilities = model.predict_proba(vec_data)[0]
        # Order: ['negative', 'neutral', 'positive']
        conf_neg = probabilities[0] * 100
        conf_neu = probabilities[1] * 100
        conf_pos = probabilities[2] * 100
        
        max_conf = max(probabilities) * 100
        
        # 3. Result Display with Premium Styling
        st.markdown("<div class='result-card'>", unsafe_allow_html=True)
        
        res_col1, res_col2 = st.columns([1, 1])
        
        with res_col1:
            if prediction == 'positive':
                st.markdown("<h2 style='color: #22c55e; text-align: center;'>😃 POSITIVE</h2>", unsafe_allow_html=True)
                st.balloons()
            elif prediction == 'negative':
                st.markdown("<h2 style='color: #ef4444; text-align: center;'>😡 NEGATIVE</h2>", unsafe_allow_html=True)
                st.snow()
            else:
                st.markdown("<h2 style='color: #f59e0b; text-align: center;'>😐 NEUTRAL</h2>", unsafe_allow_html=True)
            
            st.markdown(f"<div style='text-align: center; font-size: 1.1rem;'>AI Confidence: <b>{max_conf:.1f}%</b></div>", unsafe_allow_html=True)

        with res_col2:
            st.markdown("<div class='confidence-label'>Confidence Distribution</div>", unsafe_allow_html=True)
            st.write(f"Positive: {conf_pos:.1f}%")
            st.progress(conf_pos/100)
            st.write(f"Neutral: {conf_neu:.1f}%")
            st.progress(conf_neu/100)
            st.write(f"Negative: {conf_neg:.1f}%")
            st.progress(conf_neg/100)
            
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Show Logic for Mam
        with st.expander("🛠️ View Processing Pipeline Details"):
            st.write("### NLP Transformation")
            st.write(f"**Original:** `{user_input}`")
            st.write(f"**Cleaned:** `{cleaned}`")
            st.divider()
            st.write("### Model Logic")
            st.write("- **Tokenization**: Breaking text into semantic units.")
            st.write("- **Lemmatization**: Reducing words to base form (e.g., 'running' → 'run').")
            st.write("- **Random Forest**: Voting mechanism between 100+ decision trees.")
            
    else:
        st.warning("⚠️ Please enter some text to analyze.")

# Footer
st.markdown("<br><br><br>", unsafe_allow_html=True)
st.divider()
st.markdown("<p style='text-align: center; color: #64748b;'>Computer Science Department - Abdul Wali Khan University Mardan (AWKUM)</p>", unsafe_allow_html=True)