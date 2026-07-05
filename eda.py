import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda():
    print("--- Day 2: Starting Exploratory Data Analysis ---")
    
    # 1. Load our cleaned dataset
    df = pd.read_csv('online_retail_cleaned.csv')
    
    # Set up our visualization style
    sns.set_theme(style="whitegrid")
    
    
    # -------------------------------------------------------------
    # CHART 1: Transaction Volume by Country (Top 5 Countries)
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    # Get the value counts of transactions per country, select top 5
    top_countries = df['Country'].value_counts().head(5)
    
    sns.barplot(x=top_countries.values, y=top_countries.index, palette='viridis')
    plt.title('Top 5 Countries by Transaction Volume', fontsize=14, fontweight='bold')
    plt.xlabel('Number of Transactions', fontsize=12)
    plt.ylabel('Country', fontsize=12)
    plt.tight_layout()
    plt.savefig('top_countries.png') # Saves the chart as an image
    plt.show()
    
    print("Chart 1: Saved as 'top_countries.png'")

    # -------------------------------------------------------------
    # CHART 2: Top 10 Best-Selling Products (By Quantity Sold)
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    # Group by Description and sum the Quantity, select top 10
    top_products = df.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(10)
    
    sns.barplot(x=top_products.values, y=top_products.index, palette='rocket')
    plt.title('Top 10 Best-Selling Products (By Quantity)', fontsize=14, fontweight='bold')
    plt.xlabel('Total Quantity Sold', fontsize=12)
    plt.ylabel('Product Description', fontsize=12)
    plt.tight_layout()
    plt.savefig('top_products.png') # Saves the chart as an image
    plt.show()
    
    print("Chart 2: Saved as 'top_products.png'")

if __name__ == "__main__":
    run_eda()