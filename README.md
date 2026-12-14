# 📊 CustomerSeg.AI — Customer Segmentation Dashboard

An end-to-end Unsupervised Machine Learning web application that segments 2,216 retail customers into 5 actionable behavioral groups using **K-Means Clustering** and **Principal Component Analysis (PCA)**, paired with an interactive **Streamlit** dashboard for real-time customer prediction.

---

## ✨ Key Features
- **Automated Preprocessing Pipeline (`train.py`):** Handles missing values, extracts date features (`day`, `month`, `year`), encodes categorical columns (`LabelEncoder`), and standardizes features (`StandardScaler`).
- **Unsupervised Clustering & Dimensionality Reduction:** Groups 2,216 customers into 5 distinct behavioral segments using `KMeans (k-means++)` and projects 28 features into a 2D interactive scatter plot via `PCA`.
- **Interactive Web Dashboard (`app.py`):**
  - Displays key model metrics (Total Customers, Cluster Count, PCA Variance Captured, Features Analyzed).
  - Visualizes 2D customer clusters with interactive hover details (`Income`, `MntWines`, `NumWebPurchases`).
  - **Real-Time Segment Predictor:** Predicts a new customer's cluster and provides targeted marketing recommendations.

---

## 🎯 Customer Segments & Business Insights
| Cluster | Segment Persona | Recommended Marketing Action |
| :--- | :--- | :--- |
| **Cluster 0** | **Budget Shoppers** | Offer value combos, seasonal discounts, and essential bundle deals. |
| **Cluster 1** | **Careful Savers** | Highlight product durability, long-term ROI, and cashback rewards. |
| **Cluster 2** | **VIP High Spenders** | Target with loyalty programs, exclusive early access, and premium reward tiers. |
| **Cluster 3** | **Impulsive Spenders** | Send flash-sale alerts, limited-time offers, and trending recommendations. |
| **Cluster 4** | **Average / Mid-Tier** | Engage with personalized newsletters and mid-range cross-sell offers. |

---

## 🛠️ Tech Stack
- **Language:** Python
- **Machine Learning & Data:** Scikit-Learn, Pandas, Joblib
- **Frontend & Visualization:** Streamlit, Plotly Express

---

## 📁 Project Structure
```text
Customer-Segmentation-ML/
├── app.py                   # Interactive Streamlit web dashboard
├── train.py                 # ML preprocessing, K-Means & PCA training script
├── new.csv                  # Raw customer dataset
├── clustered_customers.csv  # Processed dataset with assigned clusters & PCA components
├── kmeans_model.pkl         # Saved K-Means model
├── scaler.pkl               # Saved StandardScaler
├── pca.pkl                  # Saved PCA transformer
├── encoders.pkl             # Saved LabelEncoders
├── feature_cols.pkl         # Feature column order
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation