import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# 1. Page Config
st.set_page_config(
    page_title="CustomerSeg.AI | Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

# 2. Custom Modern Navy & Purple UI Theme (Fixes plain black look)
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #0b0f19 0%, #131b2e 100%);
        color: #f1f5f9;
    }
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.75);
        border: 1px solid rgba(139, 92, 246, 0.35);
        padding: 16px 20px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.25);
    }
    div[data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-size: 0.9rem !important;
    }
    div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    .stButton > button {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 1.2rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        transition: all 0.2s ease-in-out;
    }
    .stButton > button:hover {
        opacity: 0.92;
        transform: translateY(-1px);
    }
    .result-card {
        background: rgba(99, 102, 241, 0.14);
        border: 1px solid rgba(139, 92, 246, 0.5);
        border-radius: 12px;
        padding: 18px;
        margin-top: 14px;
    }
    div[data-testid="stPlotlyChart"] {
        background: #131b2e;
        border: 1px solid rgba(139, 92, 246, 0.25);
        border-radius: 12px;
        padding: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Load Trained Models & Dataset
kmeans = joblib.load('kmeans_model.pkl')
scaler = joblib.load('scaler.pkl')
pca = joblib.load('pca.pkl')
encoders = joblib.load('encoders.pkl')
feature_cols = joblib.load('feature_cols.pkl')
df = pd.read_csv('clustered_customers.csv')

# 4. Cluster Personas & Business Insights
cluster_info = {
    0: ("Cluster 0 — Budget Shoppers", "Offer value combos, seasonal discounts, and essential bundle deals."),
    1: ("Cluster 1 — Careful Savers", "Highlight product durability, long-term ROI, and cashback rewards."),
    2: ("Cluster 2 — VIP High Spenders", "Target with loyalty programs, exclusive early access, and premium reward tiers."),
    3: ("Cluster 3 — Impulsive Spenders", "Send flash-sale alerts, limited-time offers, and trending recommendations."),
    4: ("Cluster 4 — Average / Mid-Tier", "Engage with personalized newsletters and mid-range cross-sell offers.")
}

# 5. Header
st.markdown("## 📊 CustomerSeg.AI — Customer Segmentation Dashboard")
st.caption("Unsupervised Machine Learning Pipeline using K-Means Clustering & Principal Component Analysis (PCA)")

# 6. Top 4 Styled Metric Cards
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", f"{len(df):,}")
col2.metric("Clusters (K)", "5")
col3.metric("PCA Variance Captured", f"{sum(pca.explained_variance_ratio_)*100:.1f}%")
col4.metric("Features Analyzed", f"{len(feature_cols)}")

st.markdown("<br>", unsafe_allow_html=True)

# 7. Main 2-Column Dashboard
left_col, right_col = st.columns([1.45, 1], gap="large")

with left_col:
    st.subheader("Cluster Visualization (2D PCA Projection)")
    df['Segment'] = df['Cluster'].map(lambda x: cluster_info[x][0])
    
    color_map = {
        "Cluster 0 — Budget Shoppers": "#38bdf8",
        "Cluster 1 — Careful Savers": "#10b981",
        "Cluster 2 — VIP High Spenders": "#a855f7",
        "Cluster 3 — Impulsive Spenders": "#f43f5e",
        "Cluster 4 — Average / Mid-Tier": "#f59e0b"
    }
    
    fig = px.scatter(
        df, x='PC1', y='PC2', color='Segment',
        color_discrete_map=color_map,
        hover_data=['Income', 'MntWines', 'NumWebPurchases'],
        template="plotly_dark", height=490
    )
    fig.update_layout(
        paper_bgcolor="#131b2e",
        plot_bgcolor="#0b0f19",
        font=dict(color="#e2e8f0"),
        margin=dict(l=20, r=20, t=20, b=80),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5
        ),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)", zerolinecolor="rgba(148, 163, 184, 0.25)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.15)", zerolinecolor="rgba(148, 163, 184, 0.25)")
    )
    fig.update_traces(marker=dict(size=7, opacity=0.85))
    st.plotly_chart(fig, use_container_width=True)

with right_col:
    st.subheader("New Customer Segment Predictor")
    income = st.slider("Annual Income ($)", 5000, 150000, 65000, step=1000)
    wine_spend = st.slider("Wine / Premium Spend ($)", 0, 1500, 450, step=10)
    meat_spend = st.slider("Meat / Grocery Spend ($)", 0, 1500, 250, step=10)
    birth_year = st.number_input("Year of Birth", 1940, 2006, 1990)

    c1, c2 = st.columns(2)
    edu_options = list(encoders['Education'].classes_)
    default_edu = edu_options.index('Graduation') if 'Graduation' in edu_options else 0
    education = c1.selectbox("Education Level", edu_options, index=default_edu)

    marital_options = [m for m in encoders['Marital_Status'].classes_ if m not in ['Absurd', 'YOLO']]
    default_mar = marital_options.index('Married') if 'Married' in marital_options else 0
    marital = c2.selectbox("Marital Status", marital_options, index=default_mar)

    web_purchases = c1.number_input("Web Purchases / Month", 0, 30, 6)
    store_purchases = c2.number_input("Store Purchases / Month", 0, 30, 5)

    if st.button("✨ Predict Segment", use_container_width=True):
        sample = df[feature_cols].median().to_dict()
        sample['Income'] = income
        sample['MntWines'] = wine_spend
        sample['MntMeatProducts'] = meat_spend
        sample['Year_Birth'] = birth_year
        sample['Education'] = encoders['Education'].transform([education])[0]
        sample['Marital_Status'] = encoders['Marital_Status'].transform([marital])[0]
        sample['NumWebPurchases'] = web_purchases
        sample['NumStorePurchases'] = store_purchases

        input_df = pd.DataFrame([sample])[feature_cols]
        input_scaled = scaler.transform(input_df)
        pred_cluster = int(kmeans.predict(input_scaled)[0])

        name, insight = cluster_info[pred_cluster]
        st.markdown(f"""
            <div class="result-card">
                <div style="font-size:0.85rem; color:#a5b4fc; font-weight:600;">PREDICTED SEGMENT</div>
                <div style="font-size:1.3rem; color:#ffffff; font-weight:700; margin:4px 0 10px 0;">{name}</div>
                <div style="font-size:0.92rem; color:#cbd5e1;"><strong>Actionable Insight:</strong> {insight}</div>
            </div>
        """, unsafe_allow_html=True)