# app.py
# DASHBOARD ANALISIS SENTIMEN – POWER BI LEVEL (FINAL & STABLE)

import streamlit as st
import pandas as pd
import plotly.express as px
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ============================
# PAGE CONFIG
# ============================
st.set_page_config(
    page_title="Sentiment Review Analytics",
    page_icon="📊",
    layout="wide"
)

# ============================
# DARK MODE + ANIMATION CSS
# ============================
st.markdown("""
<style>
body {background-color:#0e1117;}
.dashboard-header{
    background: linear-gradient(90deg,#0f2027,#203a43,#2c5364);
    padding:24px;border-radius:16px;text-align:center
}
.dashboard-header h1{color:white;margin-bottom:5px}
.dashboard-header p{color:#c7d4e0}
.kpi-card{
    background:#161b22;padding:20px;border-radius:16px;
    box-shadow:0 6px 20px rgba(0,0,0,.4);
    transition:all .3s ease
}
.kpi-card:hover{transform:translateY(-6px)}
.kpi-icon{font-size:26px;margin-bottom:5px}
.section-title{font-size:20px;font-weight:600;margin-bottom:12px;color:#e6edf3}
</style>
""", unsafe_allow_html=True)

# ============================
# HEADER
# ============================
st.markdown("""
<div class="dashboard-header">
    <h1>📊 Sentiment Rating & Review Analytics</h1>
    <p>Advanced Sentiment Dashboard – Famigo Reviews</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ============================
# LOAD DATA
# ============================
@st.cache_data
def load_data():
    return pd.read_csv("final_labeling.csv")

data = load_data()

# ============================
# SIDEBAR FILTER
# ============================
st.sidebar.markdown("## 🔎 Filters")
label_filter = st.sidebar.multiselect(
    "Sentiment",
    data['final_label'].unique(),
    default=list(data['final_label'].unique())
)
filtered_data = data[data['final_label'].isin(label_filter)]

# ============================
# KPI SECTION
# ============================
st.markdown("<div class='section-title'>Key Metrics</div>", unsafe_allow_html=True)

k1,k2,k3,k4 = st.columns(4)

with k1:
    st.markdown("<div class='kpi-card'><div class='kpi-icon'>📝</div>",unsafe_allow_html=True)
    st.metric("Total Reviews", len(filtered_data))
    st.markdown("</div>",unsafe_allow_html=True)

with k2:
    st.markdown("<div class='kpi-card'><div class='kpi-icon'>😊</div>",unsafe_allow_html=True)
    st.metric("Positive", (filtered_data['final_label']=='Positif').sum())
    st.markdown("</div>",unsafe_allow_html=True)

with k3:
    st.markdown("<div class='kpi-card'><div class='kpi-icon'>😡</div>",unsafe_allow_html=True)
    st.metric("Negative", (filtered_data['final_label']=='Negatif').sum())
    st.markdown("</div>",unsafe_allow_html=True)

with k4:
    st.markdown("<div class='kpi-card'><div class='kpi-icon'>📊</div>",unsafe_allow_html=True)
    st.metric("Dataset", "Famigo")
    st.markdown("</div>",unsafe_allow_html=True)

# ============================
# SENTIMENT DISTRIBUTION
# ============================
st.markdown("<br><div class='section-title'>Sentiment Distribution</div>", unsafe_allow_html=True)

c1,c2 = st.columns(2)

with c1:
    fig_pie = px.pie(
        filtered_data,
        names='final_label',
        hole=.45,
        template='plotly_dark'
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with c2:
    sentiment_counts = filtered_data['final_label'].value_counts().reset_index()
    sentiment_counts.columns = ['sentiment', 'count']

    fig_bar = px.bar(
        sentiment_counts,
        x='sentiment',
        y='count',
        color='sentiment',
        template='plotly_dark'
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# ============================
# LIVE SENTIMENT CHECKER
# ============================
st.markdown("<br><div class='section-title'>Live Sentiment Checker</div>", unsafe_allow_html=True)

input_text = st.text_area("Masukkan komentar pengguna")

stemmer = StemmerFactory().create_stemmer()
stopwords = set(StopWordRemoverFactory().get_stop_words())

def clean(text):
    text = re.sub(r'[^a-zA-Z ]',' ',text.lower())
    return ' '.join([stemmer.stem(w) for w in text.split() if w not in stopwords])

@st.cache_resource
def build_model(df):
    X = df['steming_data']
    y = df['final_label']
    tfidf = TfidfVectorizer()
    X_vec = tfidf.fit_transform(X)
    model = SVC(kernel='linear')
    model.fit(X_vec, y)
    return model, tfidf

model, tfidf = build_model(data)

if st.button("🔍 Analyze Sentiment"):
    if input_text.strip():
        vec = tfidf.transform([clean(input_text)])
        pred = model.predict(vec)[0]
        if pred == "Positif":
            st.success("😊 Positive Sentiment Detected")
        else:
            st.error("😡 Negative Sentiment Detected")

# ============================
# TABLE VIEW
# ============================
st.markdown("<br><div class='section-title'>Data Preview</div>", unsafe_allow_html=True)
st.dataframe(filtered_data[['final_label','steming_data']].head(15), use_container_width=True)

st.caption("Power BI Style Sentiment Dashboard – Final Project Data Mining")
