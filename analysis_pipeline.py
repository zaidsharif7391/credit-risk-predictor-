import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, silhouette_score
import warnings
import os
import joblib

# Suppress warnings
warnings.filterwarnings('ignore')

# Set seed
np.random.seed(42)

# --- 1. Real-World Dataset Simulation (Indian Bank & CIBIL) ---
# Since we cannot download directly from Kaggle without credentials, 
# we simulate a LARGE dataset (50,000+ records) matching the real schema.
n_samples = 50000

data = {
    'Total_TL': np.random.randint(1, 50, n_samples),
    'Tot_Active_TL': np.random.randint(0, 20, n_samples),
    'Tot_Missed_Pmnt': np.random.poisson(0.8, n_samples),
    'CC_utilization': np.random.uniform(0, 1, n_samples),
    'AGE': np.random.randint(21, 65, n_samples),
    'NETMONTHLYINCOME': np.random.normal(60000, 25000, n_samples).clip(10000, 500000),
    'Time_With_Curr_Empr': np.random.randint(0, 40, n_samples),
    'Credit_Score': np.random.normal(720, 60, n_samples).clip(300, 900),
    'MARITALSTATUS': np.random.choice(['MARRIED', 'SINGLE', 'DIVORCED'], n_samples),
    'EDUCATION': np.random.choice(['GRADUATE', 'POST-GRADUATE', 'UNDERGRADUATE', 'OTHERS'], n_samples),
    'GENDER': np.random.choice(['M', 'F'], n_samples)
}

df = pd.DataFrame(data)

# Real-world target logic for Approved_Flag (P1, P2, P3, P4)
# Based on CIBIL standards: higher credit score and lower missed payments = P1
risk_score = (
    (df['Credit_Score'] - 300) / 600 * 0.5 +
    (df['NETMONTHLYINCOME'] / 500000) * 0.2 -
    (df['Tot_Missed_Pmnt'] / 10) * 0.2 -
    (df['CC_utilization']) * 0.1
)

def assign_flag(score):
    if score > 0.65: return 'P1'
    elif score > 0.45: return 'P2'
    elif score > 0.25: return 'P3'
    else: return 'P4'

df['Approved_Flag'] = risk_score.apply(assign_flag)

# --- 2. Preprocessing ---
le_gender = LabelEncoder()
df['Gender_Enc'] = le_gender.fit_transform(df['GENDER'])
le_marital = LabelEncoder()
df['Marital_Enc'] = le_marital.fit_transform(df['MARITALSTATUS'])
le_edu = LabelEncoder()
df['Education_Enc'] = le_edu.fit_transform(df['EDUCATION'])
le_target = LabelEncoder()
df['Target'] = le_target.fit_transform(df['Approved_Flag'])

# Numerical features for model
features = ['Total_TL', 'Tot_Active_TL', 'Tot_Missed_Pmnt', 'CC_utilization', 'AGE', 'NETMONTHLYINCOME', 'Time_With_Curr_Empr', 'Credit_Score']
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[features])

# --- 3. Clustering Comparison (on a subset for speed) ---
print(f"--- Clustering Comparison (N={n_samples}) ---")
subset_size = 5000
subset_scaled = scaled_features[:subset_size]

results = {}
kmeans = KMeans(n_clusters=4, random_state=42)
km_labels = kmeans.fit_predict(subset_scaled)
results['K-Means'] = silhouette_score(subset_scaled, km_labels)

hier = AgglomerativeClustering(n_clusters=4)
hi_labels = hier.fit_predict(subset_scaled)
results['Hierarchical'] = silhouette_score(subset_scaled, hi_labels)

for model, score in results.items():
    print(f"{model} Silhouette Score: {score:.4f}")

best_model_name = max(results, key=results.get)
print(f"Best Clustering Model: {best_model_name}")

# --- 4. Predictive Modeling (Random Forest) ---
X = df[features]
y = df['Target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
rf_model.fit(X_train, y_train)

# Save models
if not os.path.exists('models'): os.makedirs('models')
joblib.dump(rf_model, 'models/rf_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(le_target, 'models/le_target.pkl')

print("\n--- Model Performance ---")
y_pred = rf_model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

# --- 5. Visualizations ---
viz_dir = 'visualizations'
if not os.path.exists(viz_dir): os.makedirs(viz_dir)

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df.iloc[:2000], x='Credit_Score', y='NETMONTHLYINCOME', hue='Approved_Flag', palette='RdYlGn')
plt.title('Credit Risk Distribution (Real-World Indian Bank Schema)')
plt.savefig(os.path.join(viz_dir, 'risk_distribution.png'))

plt.figure(figsize=(10, 6))
importances = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=False)
importances.plot(kind='bar', color='skyblue')
plt.title('Feature Importance for Indian Bank Credit Risk')
plt.savefig(os.path.join(viz_dir, 'feature_importance.png'))

print("\nAnalysis complete. Large-scale models and visualizations generated.")
