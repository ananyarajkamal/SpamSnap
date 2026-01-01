import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords (run once)
nltk.download('stopwords')

# =============================
# Page Config
# =============================
st.set_page_config(
    page_title="Spam Message Detector",
    page_icon="📩",
    layout="centered"
)

# =============================
# Load Model & Vectorizer
# =============================
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# =============================
# NLP Utilities
# =============================
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z]', ' ', text)
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

# =============================
# Custom CSS
# =============================
st.markdown("""
<style>
body {
    background-color: #fafafa;
}
.main {
    background-color: #fafafa;
}
.header {
    background: linear-gradient(45deg, #f58529, #dd2a7b, #8134af);
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    color: white;
    font-size: 32px;
    font-weight: bold;
}
.card {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 0px 15px rgba(0,0,0,0.1);
    margin-top: 25px;
}
textarea {
    border-radius: 10px !important;
}
.stButton>button {
    background: linear-gradient(45deg, #f58529, #dd2a7b);
    color: white;
    border-radius: 10px;
    height: 45px;
    font-size: 18px;
    width: 100%;
}
.result-spam {
    background-color: #ffe6e6;
    padding: 15px;
    border-radius: 10px;
    color: #cc0000;
    font-size: 20px;
    text-align: center;
}
.result-ham {
    background-color: #e6fff2;
    padding: 15px;
    border-radius: 10px;
    color: #00804d;
    font-size: 20px;
    text-align: center;
}
.confidence {
    margin-top: 10px;
    font-size: 16px;
    text-align: center;
    color: #555;
}
.footer {
    text-align: center;
    margin-top: 30px;
    font-size: 14px;
    color: #999;
}
</style>
""", unsafe_allow_html=True)

# =============================
# UI Layout
# =============================
st.markdown('<div class="header">📩 Spam Message Detector</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)

msg = st.text_area(
    "Paste message text here 👇",
    placeholder="Paste any message content (SMS, email body, WhatsApp text, etc.)"
)

if st.button("Analyze Message"):
    if msg.strip() == "":
        st.warning("⚠️ Please enter a message")
    else:
        cleaned = clean_text(msg)
        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)[0]
        proba = model.predict_proba(vector)[0]

        if prediction == 1:
            confidence = proba[1] * 100
            st.markdown(
                '<div class="result-spam">🚨 SPAM MESSAGE</div>',
                unsafe_allow_html=True
            )
        else:
            confidence = proba[0] * 100
            st.markdown(
                '<div class="result-ham">✅ NOT SPAM</div>',
                unsafe_allow_html=True
            )

        st.markdown(
            f'<div class="confidence">Confidence: {confidence:.2f}%</div>',
            unsafe_allow_html=True
        )

st.markdown('</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="footer">Built with ❤️ using NLP & Machine Learning</div>',
    unsafe_allow_html=True
)
