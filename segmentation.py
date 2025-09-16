import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import scipy.cluster.hierarchy as sch

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sns.set_style('whitegrid')
df = pd.read_csv('21-Days-21-Projects-Dataset/Datasets/Mall_Customers.csv')
print("Data Shape:", df.shape)
print(df.head())
# Lets begine the EDA
print("Data info:")
print(df.info())
# insights: 200 rows, 5 columns, no missing values
print("Data Description:")
print(df.describe())
# insights: Age is between 18 and 70, Annual Income is between 15 and 137, Spending Score is between 1 and 99
# Univariate Analysis
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('Distributions of Customer Features', fontsize=16)

sns.histplot(ax=axes[0], data=df, x='Age', kde=True, bins=20, hue='Gender').set_title('Age Distribution')
sns.histplot(ax=axes[1], data=df, x='Annual Income (k$)', kde=True, bins=20, hue='Gender').set_title('Annual Income Distribution')
sns.histplot(ax=axes[2], data=df, x='Spending Score (1-100)', kde=True, bins=20, hue='Gender').set_title('Spending Score Distribution')

plt.show()
# insights: Age distribution is right skewed, Annual Income distribution is right skewed, Spending Score distribution is right skewed
# Bivariate Analysis
sns.pairplot(df, vars = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)'], hue = 'Gender', diag_kind = 'kde')
plt.suptitle('Pair Plot of Customer Features', y = 1.02)
plt.suptitle('Pair Plot of Customer Features', y = 1.02)
plt.show()
# insights: best clusters shown is between annual income and spending score, 2nd best is between age and spending score
# Multivariate Analysis
fig = px.scatter_3d(df,
                    x='Annual Income (k$)',
                    y='Spending Score (1-100)',
                    z='Age',
                    color='Gender',
                    title='3D View of Customer Data')
fig.show()

#We will find the optimal number of clusters for the annual income and spending score by using the elbow method
X1 = df[['Annual Income (k$)', 'Spending Score (1-100)']]
scaler1 = StandardScaler()
X1_scaled = scaler1.fit_transform(X1)
wcss1 = []
for k in range(1, 11):
    kmeans1 = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans1.fit(X1_scaled)
    wcss1.append(kmeans1.inertia_)
plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), wcss1, marker='o', linestyle='--')
plt.title('Elbow Method for Annual Income and Spending Score Segmentation')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS (Inertia)')
plt.xticks(range(1, 11))
plt.show()
# insights: the optimal number of clusters for the annual income and spending score is 5
# We will now build and fit the final model for annual income and spending score segmentation
# kmeans++ will be used to initialize the centroids
kmeans1 = KMeans(n_clusters=5, init='k-means++', random_state=42, n_init=10)
df['Income_Cluster'] = kmeans1.fit_predict(X1_scaled)
# income cluster is a new coloumn in dataframe that has numbers from 0 to 4(clusters) 
# based on the annual income and spending score for each customer(data point)
plt.figure(figsize=(12, 8))
sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)',
                hue='Income_Cluster', palette='viridis', s=100, alpha=0.8, edgecolor='black')
plt.title('Customer Segments by Income and Spending')
plt.legend(title='Cluster')
plt.show()
# all we did was change hue from gender to income cluster(our clusters we found)

# time for some analysis
cluster_profiles1 = df.groupby('Income_Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean().round(2)
cluster_profiles1['Size'] = df['Income_Cluster'].value_counts()
print("--- Income-Based Cluster Profiles ---")
print(cluster_profiles1)
print("--- Analysis of Income-Based Cluster Profiles ---")
print("Cluster 0 (Careful High-Earners): High income (~88k) but low spending (~17). Cautious, value-driven buyers.")
print("Cluster 1 (Standard): Average income (~55k) and spending (~50). This is the largest, core customer group.")
print("Cluster 2 (Budget Shoppers): Low income (~26k) and low spending (~21). Highly price-sensitive.")
print("Cluster 3 (Target - High Value): High income (~87k) and high spending (~82). The mall's prime target.")
print("Cluster 4 (Enthusiasts):Low income (~26k) but high spending (~79). Likely young, trend-focused shoppers.")
# insights: the optimal number of clusters for the age and spending score 
X2 = df[['Age', 'Spending Score (1-100)']]
scaler2 = StandardScaler()
X2_scaled = scaler2.fit_transform(X2)

# 2. Implement the Elbow Method
wcss2 = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X2_scaled)
    wcss2.append(kmeans.inertia_)

# 3. Plot the Elbow Curve
plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), wcss2, marker='o', linestyle='--')
plt.title('Elbow Method for Age-Spending Segmentation')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS (Inertia)')
plt.xticks(range(1, 11))
plt.show()
# Build and fit the final model for age segmentation
kmeans2 = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)
df['Age_Cluster'] = kmeans2.fit_predict(X2_scaled)

# Visualize the new clusters
plt.figure(figsize=(12, 8))
sns.scatterplot(data=df, x='Age', y='Spending Score (1-100)',
                hue='Age_Cluster', palette='magma', s=100, alpha=0.8, edgecolor='black')
plt.title('Customer Segments by Age and Spending')
plt.legend(title='Cluster')
plt.show()
# #### 4.1 Interpreting the Age-Based Segments
# This model gives us a different perspective:
# - Young High-Spenders: Customers under 40 with low-to-moderate spending.
# - Older Average-Spenders: Customers over 40 with moderate spending scores.
# - Older Low-Spenders: A small group of older customers with very low spending scores.
# lets explore gender vs spending score
df_encoded = pd.get_dummies(df, columns=['Gender'], drop_first=True, dtype=int)
print(df_encoded.head())
# Gender is now encoded as 0 and 1
X3 = df_encoded[['Gender_Male', 'Spending Score (1-100)']]
scaler3 = StandardScaler()
X3_scaled = scaler3.fit_transform(X3)
wcss3 = []
for k in range(1, 11):
    kmeans3 = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans3.fit(X3_scaled)
    wcss3.append(kmeans3.inertia_)
plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), wcss3, marker='o', linestyle='--')
plt.title('Elbow Method for Gender and Spending Score Segmentation')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS (Inertia)')
plt.xticks(range(1, 11))
plt.show()
# we can tell optimal number of clusters is 4
# Build and fit the final model for gender segmentation
kmeans3 = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)
df_encoded['Gender_Cluster'] = kmeans3.fit_predict(X3_scaled)
# Visualize the new clusters
plt.figure(figsize=(12, 8))
sns.scatterplot(data=df_encoded, x='Gender_Male', y='Spending Score (1-100)',
                hue='Gender_Cluster', palette='viridis', s=100, alpha=0.8, edgecolor='black')
plt.title('Customer Segments by Gender and Spending')
plt.legend(title='Cluster')
plt.show()
# insights: not that useful