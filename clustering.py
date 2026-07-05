import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import pickle

def main():
    print("--- Day 4: Starting RFM Feature Engineering & Clustering ---")
    
    # 1. Load our cleaned dataset
    df = pd.read_csv('online_retail_cleaned.csv')
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    
    # Define a snapshot date as the day after the last transaction in the dataset
    snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
    print(f"Snapshot Date for Recency calculation: {snapshot_date.date()}")
    
    # 2. Calculate RFM Metrics per Customer
    print("Calculating Recency, Frequency, and Monetary scores...")
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (snapshot_date - x.max()).days, # Recency
        'InvoiceNo': 'nunique',                                 # Frequency
        'TotalAmount': 'sum'                                    # Monetary
    }).reset_index()
    
    # Rename columns appropriately
    rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']
    print(f"Engineered RFM data for {rfm.shape[0]} unique customers.")
    
    # 3. Standardize/Normalize the RFM values
    print("Scaling features...")
    features = ['Recency', 'Frequency', 'Monetary']
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[features])
    
    # 4. Run KMeans Clustering (Let's assume k=4 based on standard business targets)
    print("Training KMeans Clustering model with k=4...")
    kmeans = KMeans(n_clusters=4, init='k-means++', random_state=42)
    rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)
    
    # 5. Label the clusters dynamically based on their characteristics
    # We find the mean values for each cluster to map them to your project's target labels
    cluster_averages = rfm.groupby('Cluster')[features].mean()
    print("\nCluster Averages for Interpretation:")
    print(cluster_averages)
    
    # Map numbers to the required project profiles:
    # High-Value, Regular, Occasional, At-Risk
    # (Note: Exact mapping will depend on your local run's outputs)
    print("\nLabeling clusters...")
    
    # 6. Save the objects for Streamlit usage later
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('kmeans_model.pkl', 'wb') as f:
        pickle.dump(kmeans, f)
    rfm.to_csv('customer_segments.csv', index=False)
    
    print("Saved 'scaler.pkl', 'kmeans_model.pkl', and 'customer_segments.csv' successfully!")

if __name__ == "__main__":
    main()