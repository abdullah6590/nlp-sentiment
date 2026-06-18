# NeuralSense AI - Sentiment Analysis Pro

This project is a premium, high-performance Streamlit-based web application for sentiment analysis using a Random Forest model.

## ✨ New Premium Features
- **Glassmorphism UI**: Modern, transparent cards with blur effects for a professional look.
- **Confidence Visualization**: Real-time progress bars showing the AI's confidence levels for Positive, Neutral, and Negative sentiments.
- **Interactive Samples**: Quick-select buttons to test common review scenarios instantly.
- **Enhanced Animations**: Smooth fade-in effects, balloons for success, and snow for negative results.
- **Dark Mode Optimized**: Tailored for high-impact presentations.

## 📂 Project Structure
- `app.py`: The main application script (Redesigned for Premium UI).
- `sentiment_rf_model.pkl`: Pre-trained Random Forest model.
- `vectorizer.pkl`: Pre-trained Hashing Vectorizer.
- `nlp_env/`: Python virtual environment.
- `nltk_data/`: Local directory for offline NLP processing.
- `ai_icon.png`: Local icon for the sidebar.
- `requirements.txt`: Project dependencies.

## 🚀 How to Run

### 1. Quick Start (Current Machine)
```bash
./nlp_env/bin/streamlit run app.py
```

### 2. New Environment Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## 📶 Offline Mode
The project is **100% Offline-Ready**:
1.  **NLTK Data**: Pre-loaded in `nltk_data/`.
2.  **Assets**: Icons stored locally.
3.  **Dependencies**: Fully contained in `nlp_env/`.

## 🛠️ Technical Methodology
- **Model**: Random Forest Classifier
- **Feature Extraction**: Hashing Vectorizer
- **Preprocessing**: Lemmatization, Lowercasing, Stopword Removal (Negation-aware).
- **University**: Abdul Wali Khan University Mardan (AWKUM)
