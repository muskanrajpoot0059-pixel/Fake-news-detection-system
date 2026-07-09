import streamlit as st
import sys
import pickle
import pandas as pd
import re
import string


import joblib

LR = pickle.load(open("LR.pkl", "rb"))
DT = pickle.load(open("DT.pkl", "rb"))
RFC = joblib.load("RFC.pkl")
vectrorization = pickle.load(open("vectorizer.pkl", "rb"))


def  word_drop(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\\W', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

def output_label(label):
    if label == 0:
        return "Fake News"
    elif label == 1:
        return "Real News"
    

def predict_news(news):

    news = word_drop(news)

    news_vector = vectrorization.transform([news])

    pred_LR = LR.predict(news_vector)[0]
    pred_DT = DT.predict(news_vector)[0]
    pred_RFC = RFC.predict(news_vector)[0]


    return (
        output_label(pred_LR),
        output_label(pred_DT),
        output_label(pred_RFC),
    )

# -----------------------------
# STREAMLIT UI
# -----------------------------

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide"
)

st.markdown("""
<style>

.main{
    background-color:#0E1117;
}

h1{
    text-align:center;
    color:#ffffff;
}

.result{
    padding:15px;
    border-radius:10px;
    font-size:22px;
    font-weight:bold;
    text-align:center;
}

.fake{
    background:#ff4b4b;
    color:white;
}

.real{
    background:#00C851;
    color:white;
}

textarea{
    font-size:18px !important;
}

.stButton>button{
    width:100%;
    height:55px;
    font-size:20px;
    border-radius:10px;
    background-color:#0068c9;
    color:white;
}

.stButton>button:hover{
    background-color:#004d99;
    color:white;
}

</style>
""", unsafe_allow_html=True)

st.title("📰 Fake News Detection System")

st.markdown(
"""
### Check whether a news article is **Real** or **Fake** using Machine Learning.

Paste any news article below and click **Predict**.
"""
)

news = st.text_area(
    "📝 Enter News Article",
    height=250,
    placeholder="Paste news article here..."
)

if st.button("🔍 Predict"):

    if news.strip() == "":
        st.warning("Please enter a news article.")
    else:
        lr, dt,  rfc = predict_news(news)
        models = [lr, dt, rfc]
        final_prediction = max(set(models), key=models.count)
        st.markdown("---")
        st.subheader("Prediction Result")
        if final_prediction == "Fake News":
            st.markdown(
                '<div class="result fake">❌ FAKE NEWS</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="result real">✅ REAL NEWS</div>',
                unsafe_allow_html=True
            )
with st.expander("📊 View Individual Model Details"):
    st.markdown("### 🔹 Logistic Regression")
    st.write("Accuracy: 98.65%")
    st.write("Description: Logistic Regression classifies news into Real or Fake based on learned patterns in the text.")
    st.markdown("---")
    st.markdown("### 🌳 Decision Tree")
    st.write("Accuracy: 99.55%")
    st.write("Description: Decision Tree makes predictions by following a tree-like structure of decisions.")
    st.markdown("---")
    st.markdown("### 🌲 Random Forest")
    st.write("Accuracy: 98.45%")
    st.write("Description: Random Forest combines multiple Decision Trees and uses majority voting to make a prediction.")
st.markdown("---")
st.markdown("""
<div style='text-align:center;color:gray;'>
© 2026 Fake News Detection System
Developed by <b>Muskan Rajpoot</b>
</div>
""", unsafe_allow_html=True)
