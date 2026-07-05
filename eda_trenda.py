import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    print("--- Completing Day 2/3 EDA Trends ---")
    df = pd.read_csv('online_retail_cleaned.csv')
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    
    # Extract Month-Year for timeline tracking
    df['YearMonth'] = df['InvoiceDate'].dt.to_period('M')
    
    sns.set_theme(style="whitegrid")
    
    # -------------------------------------------------------------
    # CHART 3: Monthly Revenue Trend
    #--------------------------------------------- ----------------
    plt.figure(figsize=(12, 5))
    monthly_sales = df.groupby('YearMonth')['TotalAmount'].sum().reset_index()
    monthly_sales['YearMonth'] = monthly_sales['YearMonth'].astype(str)
    
    sns.lineplot(data=monthly_sales, x='YearMonth', y='TotalAmount', marker='o', color='b', linewidth=2.5)
    plt.title('Monthly Sales Revenue Trend', fontsize=14, fontweight='bold')
    plt.xlabel('Month', fontsize=12)
    plt.ylabel('Total Revenue', fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('monthly_revenue.png')
    plt.show()
    print("Saved 'monthly_revenue.png'!")
    
    # -------------------------------------------------------------
    # CHART 4: Monetary Distribution per Customer
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    customer_spend = df.groupby('CustomerID')['TotalAmount'].sum()
    
    # Filter extreme outliers momentarily just so we can see the distribution clearly
    customer_spend_filtered = customer_spend[customer_spend < customer_spend.quantile(0.95)]
    
    sns.histplot(customer_spend_filtered, bins=40, kde=True, color='purple')
    plt.title('Monetary Spend Distribution per Customer (95th Percentile)', fontsize=14, fontweight='bold')
    plt.xlabel('Total Spend Amount', fontsize=12)
    plt.ylabel('Number of Customers', fontsize=12)
    plt.tight_layout()
    plt.savefig('monetary_distribution.png')
    plt.show()
    print("Saved 'monetary_distribution.png'!")

if __name__ == "__main__":
    main()