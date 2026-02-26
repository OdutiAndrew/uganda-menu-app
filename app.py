# =========================================
# Uganda Restaurant Menu Clustering - Full Dashboard
# =========================================

import streamlit as st
import pickle
import pandas as pd
from collections import Counter
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Uganda Restaurant Menu Dashboard",
    page_icon="🍽️",
    layout="wide"
)

# -----------------------------
# Load models and dataset
# -----------------------------
with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("svd_reducer.pkl", "rb") as f:
    svd = pickle.load(f)

with open("kmeans_model.pkl", "rb") as f:
    kmeans = pickle.load(f)

with open("Oduti.pkl", "rb") as f:
    df_cleaned = pickle.load(f)

# Ensure cluster column exists
if 'cluster' not in df_cleaned.columns:
    X_tfidf_all = tfidf.transform(df_cleaned['processed_text'])
    X_reduced_all = svd.transform(X_tfidf_all)
    df_cleaned['cluster'] = kmeans.predict(X_reduced_all)

# -----------------------------
# Cluster colors & icons
# -----------------------------
cluster_colors = {0:"#FF9999",1:"#99CCFF",2:"#99FF99",3:"#FFCC99"}
cluster_icons = {0:"🍔",1:"🥐",2:"🍳",3:"🍖"}

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("🍴 Uganda Restaurant Menu Dashboard")
st.sidebar.markdown("""
This dashboard allows you to:
- Predict cluster for a menu item.
- Explore clusters & top keywords.
- Visualize cluster distribution & word clouds.
""")
tab = st.sidebar.radio("Select Page", ["Prediction", "Cluster Stats", "Top Words", "Word Clouds"])

# -----------------------------
# PAGE 1: Prediction
# -----------------------------
if tab == "Prediction":
    st.title("🍽️ Menu Item Cluster Prediction")
    st.markdown("Enter a menu item or description to see which cluster it belongs to.")

    user_input = st.text_area("Enter menu item:", placeholder="e.g., Grilled chicken with fries")

    if st.button("Predict Cluster"):
        if user_input.strip() == "":
            st.warning("⚠️ Please enter some text.")
        else:
            # Transform & predict
            X_tfidf_input = tfidf.transform([user_input])
            X_reduced_input = svd.transform(X_tfidf_input)
            cluster_pred = kmeans.predict(X_reduced_input)[0]

            # Prediction card
            st.markdown(f"""
            <div style="background-color:{cluster_colors[cluster_pred]};padding:15px;border-radius:10px">
            <h3 style="color:black">{cluster_icons[cluster_pred]} Predicted Cluster: {cluster_pred}</h3>
            </div>
            """, unsafe_allow_html=True)

            # Sample items
            st.subheader("Sample menu items in this cluster:")
            cluster_items = df_cleaned[df_cleaned['cluster']==cluster_pred]['menu_text'].head(10).tolist()
            for i,item in enumerate(cluster_items,1):
                st.markdown(f"**{i}.** {item}")

            # User input stats
            word_count = len(user_input.split())
            st.info(f"Number of words in input: {word_count}")

# -----------------------------
# PAGE 2: Cluster Stats
# -----------------------------
elif tab == "Cluster Stats":
    st.title("📊 Cluster Distribution")
    cluster_counts = df_cleaned['cluster'].value_counts().sort_index()
    st.bar_chart(cluster_counts)

    st.subheader("Sample items per cluster")
    for c in sorted(df_cleaned['cluster'].unique()):
        items = df_cleaned[df_cleaned['cluster']==c]['menu_text'].head(5).tolist()
        st.markdown(f"<div style='background-color:{cluster_colors[c]};padding:10px;border-radius:8px'><b>Cluster {c} {cluster_icons[c]}:</b> {', '.join(items)}</div>", unsafe_allow_html=True)

# -----------------------------
# PAGE 3: Top Words
# -----------------------------
elif tab == "Top Words":
    st.title("📝 Top Words per Cluster")
    for c in sorted(df_cleaned['cluster'].unique()):
        texts = df_cleaned[df_cleaned['cluster']==c]['processed_text']
        words = " ".join(texts).split()
        top_words = [w for w,_ in Counter(words).most_common(15)]
        st.markdown(f"<div style='background-color:{cluster_colors[c]};padding:10px;border-radius:8px'><b>Cluster {c} {cluster_icons[c]}:</b> {', '.join(top_words)}</div>", unsafe_allow_html=True)

# -----------------------------
# PAGE 4: Word Clouds
# -----------------------------
elif tab == "Word Clouds":
    st.title("🌐 Cluster Word Clouds")
    for c in sorted(df_cleaned['cluster'].unique()):
        texts = df_cleaned[df_cleaned['cluster']==c]['processed_text']
        text_str = " ".join(texts)
        wordcloud = WordCloud(width=400,height=200,background_color='white', colormap='Set2').generate(text_str)
        st.subheader(f"Cluster {c} {cluster_icons[c]}")
        st.pyplot(plt.figure(figsize=(8,4)))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.show()