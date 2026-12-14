import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

df = pd.read_csv('new.csv')

df = df.dropna().copy()
parts = df["Dt_Customer"].str.split("-", n=3, expand=True)
df["day"] = parts[0].astype(int)
df["month"] = parts[1].astype(int)
df["year"] = parts[2].astype(int)

cols_to_drop = ['ID', 'Z_CostContact', 'Z_Revenue', 'Dt_Customer']
df = df.drop([c for c in cols_to_drop if c in df.columns], axis=1)

encoders = {}
for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]):
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

scaler = StandardScaler()
data_scaled = scaler.fit_transform(df)

kmeans = KMeans(init='k-means++', n_clusters=5, max_iter=500, random_state=22)
df['Cluster'] = kmeans.fit_predict(data_scaled)

pca = PCA(n_components=2)
pca_data = pca.fit_transform(data_scaled)
df['PC1'] = pca_data[:, 0]
df['PC2'] = pca_data[:, 1]

# 8. Trained models aur clean data save karna
joblib.dump(kmeans, 'kmeans_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(pca, 'pca.pkl')
joblib.dump(encoders, 'encoders.pkl')
joblib.dump(list(df.drop(['Cluster', 'PC1', 'PC2'], axis=1).columns), 'feature_cols.pkl')
df.to_csv('clustered_customers.csv', index=False)

print("Success! Model train aur save ho gaya.")
print("Silhouette Score:", round(silhouette_score(data_scaled, df['Cluster']), 3))
print("PCA Variance Captured:", round(sum(pca.explained_variance_ratio_) * 100, 1), "%")