# =====================================
# 1. Import Libraries
# =====================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# =====================================
# 2. Load Dataset
# =====================================
data = pd.read_csv(r"C:\Users\patil\OneDrive\Desktop\intership\driving_style_dataset.csv")

print("Dataset Preview:")
print(data.head(10))

# =====================================
# 3. Feature Engineering (NEW)
# =====================================
data['driving_score'] = (
    data['acceleration'] * 0.5 +
    data['braking'] * 0.5
)

# =====================================
# 4. Feature Selection
# =====================================
features = data[['acceleration', 'braking', 'speed', 'driving_score']]

# =====================================
# 5. Data Scaling
# =====================================
scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

# =====================================
# 6. Elbow Method
# =====================================
wcss = []

for i in range(1, 6):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(scaled_data)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 6), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# =====================================
# 7. Apply K-Means
# =====================================
kmeans = KMeans(n_clusters=3, random_state=42)
data['cluster'] = kmeans.fit_predict(scaled_data)

# =====================================
# 8. Evaluate Model (NEW)
# =====================================
# =====================================
# 6. Find Best K using Silhouette Score (NEW)
# =====================================


print("\nSilhouette Scores for different K values:")

for k in range(2, 6):
    model = KMeans(n_clusters=k, random_state=42)
    labels = model.fit_predict(scaled_data)
    score = silhouette_score(scaled_data, labels)
    print(f"K = {k}, Score = {score}")

# =====================================
# 9. Label Driving Style
# =====================================
def label_cluster(row):
    if row['acceleration'] > 3 and row['braking'] > 3:
        return "Aggressive"
    elif row['acceleration'] < 2 and row['braking'] < 2:
        return "Eco"
    else:
        return "Normal"

data['driving_style'] = data.apply(label_cluster, axis=1)

# =====================================
# 10. Risk Category
# =====================================
def risk_category(style):
    if style == "Aggressive":
        return "High Risk"
    elif style == "Normal":
        return "Medium Risk"
    else:
        return "Low Risk"

data['risk'] = data['driving_style'].apply(risk_category)

# =====================================
# 11. Dynamic Premium Calculation (NEW)
# =====================================
data['premium'] = (
    1000 +
    data['acceleration'] * 500 +
    data['braking'] * 400
)

# =====================================
# 12. Category Counts
# =====================================
style_counts = data['driving_style'].value_counts()

print("\nDriving Style Count:")
print(style_counts)

# =====================================
# 13. Scatter Plot
# =====================================
plt.figure()
plt.scatter(data['acceleration'], data['braking'], c=data['cluster'])

plt.xlabel("Acceleration")
plt.ylabel("Braking")
plt.title("Driver Clusters")

plt.text(1.5, 3.5, "Eco Drivers", fontsize=10)
plt.text(4.5, 3.5, "Aggressive Drivers", fontsize=10)
plt.text(2.5, 1.5, "Normal Drivers", fontsize=10)

plt.show()

# =====================================
# 14. Pie Chart
# =====================================
plt.figure()
plt.pie(style_counts, labels=style_counts.index, autopct='%1.1f%%')
plt.title("Driving Style Distribution")
plt.show()

# =====================================
# 15. Histogram (NEW)
# =====================================
plt.figure()
plt.hist(data['acceleration'], bins=10)
plt.title("Acceleration Distribution")
plt.xlabel("Acceleration")
plt.ylabel("Frequency")
plt.show()

# =====================================
# 16. Save Output
# =====================================
data.to_csv("final_upgraded_output.csv", index=False)

print("\n✅ Final output saved as 'final_upgraded_output.csv'")
print(data.head(10))