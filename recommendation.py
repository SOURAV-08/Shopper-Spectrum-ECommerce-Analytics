import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import pickle

def main():
    print("--- Day 5: Building Product Recommendation Matrix ---")
    
    # 1. Load the cleaned dataset
    df = pd.read_csv('online_retail_cleaned.csv')
    
    # Clean description strings to prevent spacing bugs
    df['Description'] = df['Description'].str.strip()
    
    print("Creating Customer-Product matrix (this might take a minute)...")
    # 2. Pivot table: Rows are Descriptions, Columns are CustomerIDs, filled with quantity
    product_matrix = df.pivot_table(index='Description', columns='CustomerID', values='Quantity', aggfunc='sum').fillna(0)
    
    print(f"Matrix shape: {product_matrix.shape} (Unique products vs Unique customers)")
    
    # 3. Compute Cosine Similarity between items
    print("Calculating Cosine Similarity matrix...")
    product_sim = cosine_similarity(product_matrix)
    
    # Convert back to a readable DataFrame
    product_sim_df = pd.DataFrame(product_sim, index=product_matrix.index, columns=product_matrix.index)
    
    # 4. Save the similarity matrix for the Streamlit App
    with open('product_similarity.pkl', 'wb') as f:
        pickle.dump(product_sim_df, f)
        
    print("Saved 'product_similarity.pkl' successfully!")
    
    # Quick Test: Try finding recommendations for a popular item
    sample_item = product_matrix.index[0]
    print(f"\n--- Testing Recommendations for: '{sample_item}' ---")
    try:
        recommendations = product_sim_df[sample_item].sort_values(ascending=False).iloc[1:6]
        for i, (prod, score) in enumerate(recommendations.items(), 1):
            print(f"{i}. {prod} (Similarity: {score:.2f})")
    except Exception as e:
        print("Test failed. Make sure item names match exactly.", e)

if __name__ == "__main__":
    main()