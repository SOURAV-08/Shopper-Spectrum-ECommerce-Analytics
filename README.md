# Shopper Spectrum: Customer Segmentation & Product Recommendations in E-Commerce

An end-to-end data science and retail analytics web application that utilizes unsupervised machine learning to segment customers and collaborative filtering to provide real-time product recommendations[cite: 1].

---

## 🚀 Real-Time Business Use Cases
* **Targeted Marketing Campaigns:** Identify high-value segments for premium loyalty campaigns and low-engagement groups for retention efforts[cite: 1].
* **Personalized Product Recommendations:** Suggest highly relevant products to customers in real time to increase average order values[cite: 1].
* **Inventory Management & Optimization:** Anticipate product demand waves based on distinct customer segment behaviors and order frequencies[cite: 1].

---

## 🛠️ Project Tasks & Implementation

### 1. Dataset Exploration & Preprocessing
* Eliminated rows with missing critical customer identifiers (`CustomerID`)[cite: 1].
* Excluded administrative returns and cancelled transaction histories (invoices starting with 'C')[cite: 1].
* Cleaned out data entry anomalies by filtering for positive numbers across quantities and unit prices[cite: 1].

### 2. Exploratory Data Analysis (EDA)
* Analyzed global transaction counts to discover major regional distribution metrics[cite: 1].
* Uncovered top-selling inventory items and generated distributions highlighting purchase trends over time[cite: 1].

### 3. Clustering Methodology (RFM Analysis)
* Engineered behavioral features: **Recency** (days since last purchase), **Frequency** (total unique orders), and **Monetary** (total lifetime spend)[cite: 1].
* Scaled data features using `StandardScaler` to prepare for distance calculations[cite: 1].
* Formulated cluster profiles via **KMeans Clustering** to segment profiles into High-Value, Regular, Occasional, and At-Risk customers[cite: 1].

### 4. Product Recommendation Approach
* Built a dense Customer-Product interaction pivot table matrix[cite: 1].
* Computed item-to-item **Cosine Similarity** arrays via item-based collaborative filtering mechanics to yield top 5 recommendations[cite: 1].

---

## 💻 Tech Stack
* **Language:** Python
* **Data & Machine Learning:** Pandas, NumPy, Scikit-Learn
* **Visualization:** Matplotlib, Seaborn
* **Web Interface Framework:** Streamlit[cite: 1]
* **Serialization/Storage:** Pickle (`.pkl` files)

---

## 📦 How To Run This Application Locally

1. Clone or download this repository files to your local folder.
2. Initialize and activate your local Python virtual environment.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
