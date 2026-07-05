import streamlit as pd
import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Set up page configurations
st.set_page_config(page_title="Shopper Spectrum", layout="wide")

# Load models and data safely using caching
@st.cache_resource
def load_ml_components():
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('kmeans_model.pkl', 'rb') as f:
        kmeans = pickle.load(f)
    return scaler, kmeans

@st.cache_resource
def load_recommendation_matrix():
    with open('product_similarity.pkl', 'rb') as f:
        similarity_df = pickle.load(f)
    return similarity_df

# Sidebar Navigation (As shown in your project screenshots)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", ["Home", "Clustering", "Recommendation"])

# -------------------------------------------------------------
# PAGE 1: HOME PAGE
# -------------------------------------------------------------
if page == "Home":
    st.title("🛍️ Shopper Spectrum: E-Commerce Analytics")
    st.subheader("Customer Segmentation & Product Recommendations")
    st.markdown("""
    Welcome to the **Shopper Spectrum** analytical dashboard. This application helps business operations understand purchasing behavior and enhance product discovery.
    
    ### 📈 Key Capabilities:
    * **Customer Segmentation:** Powered by RFM Analysis and KMeans clustering to uncover distinct buyer behaviors.
    * **Product Recommendations:** Built using an Item-Based Collaborative Filtering matrix to recommend matching inventory items.
    """)

# -------------------------------------------------------------
# PAGE 2: CLUSTERING MODULE
# -------------------------------------------------------------
elif page == "Clustering":
    st.title("👥 Customer Segmentation Module")
    st.write("Input a customer's purchasing metrics below to predict their behavioral segment profile.")
    
    try:
        scaler, kmeans = load_ml_components()
        
        # User input boxes (Matching your exact project layout)
        recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
        frequency = st.number_input("Frequency (Number of purchases)", min_value=1, value=5, step=1)
        monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=10.0)
        
        if st.button("Predict Segment"):
            # 1. Scale input metrics
            input_data = np.array([[recency, frequency, monetary]])
            scaled_data = scaler.transform(input_data)
            
            # 2. Predict cluster group number
            cluster_id = kmeans.predict(scaled_data)[0]
            
            # 3. Dynamic Business Label Assignment matching your clustering script profiles
            # 0=Occasional, 1=At-Risk, 2=High-Value, 3=Regular
            segment_labels = {
                2: "High-Value Shopper (Premium Tier)",
                3: "Regular Shopper (Steady Purchases)",
                0: "Occasional Shopper",
                1: "At-Risk Customer"
            }
            
            label = segment_labels.get(cluster_id, f"Cluster {cluster_id}")
            
            st.success(f"**This customer belongs to:** {label}")
            
    except FileNotFoundError:
        st.error("Missing model files! Please ensure you have run your 'clustering.py' script first to generate your trained models.")

# -------------------------------------------------------------
# PAGE 3: RECOMMENDATION MODULE
# -------------------------------------------------------------
elif page == "Recommendation":
    st.title("📦 Product Recommendation Module")
    st.write("Enter an item description to find matching product associations.")
    
    try:
        similarity_df = load_recommendation_matrix()
        
        # Text input box for product name search
        product_name = st.text_input("Enter Product Name", value="10 COLOUR SPACEBOY PEN").strip().upper()
        
        if st.button("Get Recommendations"):
            if product_name in similarity_df.index:
                # Retrieve the top 5 closest items (skipping the first item as it is itself)
                recommendations = similarity_df[product_name].sort_values(ascending=False).iloc[1:6]
                
                st.subheader("Recommended Products:")
                for i, (prod, score) in enumerate(recommendations.items(), 1):
                    st.info(f"{i}️⃣ **{prod}** (Similarity Match Score: {score:.2f})")
            else:
                st.warning("Product name not found in system inventory. Please check your spelling and try again!")
                
    except FileNotFoundError:
        st.error("Missing recommendation matrix file! Please ensure you have run your 'recommendation.py' script first.")