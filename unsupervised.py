# ============================================================
# Unsupervised Learning — K-Means Customer Segmentation
# Required packages: pip install pandas numpy matplotlib seaborn scikit-learn
# Dataset needed: Mall_Customers.csv (place in the same folder)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans


# ============================================================
# SECTION 1: Read and Explore the Dataset
# ============================================================

df = pd.read_csv('Mall_Customers.csv')

print('=== Shape ===', df.shape)
print('\n=== Column Names ===\n', df.columns.tolist())
print('\n=== First 5 Rows ===\n', df.head())
print('\n=== Data Types ===\n', df.dtypes)
print('\n=== Statistical Summary ===\n', df.describe())
print('\n=== Missing Values ===\n', df.isnull().sum())
print('\n=== Any Labels? ===', 'Cluster' in df.columns, '<- No labels!')


# ============================================================
# SECTION 2: Find the Best Number of Clusters (Elbow Method)
# ============================================================

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

inertia = []
K_range = range(1, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    inertia.append(km.inertia_)

plt.figure(figsize=(9, 5))
plt.plot(K_range, inertia, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (K)', fontsize=12)
plt.ylabel('Inertia (WCSS)', fontsize=12)
plt.title('Elbow Method — Finding Best Number of Customer Groups', fontsize=14)
plt.xticks(K_range)
plt.grid(True, alpha=0.3)
plt.savefig('unsupervised_elbow.png', dpi=150, bbox_inches='tight')
print('Graph saved: unsupervised_elbow.png')
plt.show()


# ============================================================
# SECTION 3: Apply K-Means and Visualize Clusters
# ============================================================

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

colors        = ['red', 'blue', 'green', 'orange', 'purple']
cluster_names = [
    'Low Income, Low Spend',
    'Low Income, High Spend',
    'Medium Income, Medium Spend',
    'High Income, Low Spend',
    'High Income, High Spend'
]

plt.figure(figsize=(10, 7))
for i in range(5):
    cluster_data = df[df['Cluster'] == i]
    plt.scatter(cluster_data['Annual Income (k$)'],
                cluster_data['Spending Score (1-100)'],
                c=colors[i],
                label=f'Cluster {i}: {cluster_names[i]}',
                alpha=0.7, s=100)

plt.scatter(kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            s=300, c='black', marker='X',
            label='Cluster Centers', zorder=5)

plt.xlabel('Annual Income (k$)', fontsize=12)
plt.ylabel('Spending Score (1-100)', fontsize=12)
plt.title('Mall Customer Segments — K-Means Clustering\n(Unsupervised — No Labels Used)', fontsize=14)
plt.legend(fontsize=9)
plt.grid(True, alpha=0.3)
plt.savefig('unsupervised_kmeans_clusters.png', dpi=150, bbox_inches='tight')
print('Graph saved: unsupervised_kmeans_clusters.png')
plt.show()

print('\n=== Cluster Summary ===')
print(df.groupby('Cluster')[['Age', 'Annual Income (k$)',
                              'Spending Score (1-100)']].mean().round(1))

print('\n=== Cluster Sizes ===')
print(df['Cluster'].value_counts().sort_index())

print('\nUNSUPERVISED LEARNING confirmed!')
print('   No labels existed — KMeans DISCOVERED groups automatically.')
