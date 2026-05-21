# Model Logic and Technical Explanation

**Author:** Mohd Zaid Sharif
**Date:** April 10, 2026

---

## 1. Introduction
This document provides a detailed technical explanation of the analytical pipeline used in the Credit Risk Assessment and Default Prediction project. It covers the data simulation process, preprocessing steps, the comparison of various clustering algorithms, and the implementation of the Random Forest predictive model, along with how these components integrate into the Flask web application.

## 2. Data Simulation
To ensure a reproducible and robust analysis, a synthetic dataset is generated that mimics the characteristics of real-world Indian banking and CIBIL data. This simulation is crucial for developing and testing the models without relying on sensitive real customer data. The dataset includes:

*   **Demographic Features**: `Age`, `Gender`, `MaritalStatus`, `Education`.
*   **Financial Indicators**: `NetMonthlyIncome`, `Credit_Score`, `Total_TL` (Total Trade Lines), `Tot_Missed_Pmnt` (Total Missed Payments), `CC_utilization` (Credit Card Utilization), `Time_With_Curr_Empr` (Time with Current Employer).
*   **Target Variable (`Approved_Flag`)**: This is a simulated risk category (P1 to P4, where P1 is lowest risk and P4 is highest risk) derived from a calculated `risk_score`. The `risk_score` is a weighted combination of `Credit_Score` (positive impact), `NetMonthlyIncome` (positive impact), `Tot_Missed_Pmnt` (negative impact), and `CC_utilization` (negative impact). This ensures a logical relationship between features and the target variable, making the predictive task meaningful.

## 3. Preprocessing
Before any modeling can occur, the raw simulated data undergoes several preprocessing steps:

*   **Categorical Encoding**: `Gender`, `MaritalStatus`, `Education`, and the `Approved_Flag` (target variable) are converted into numerical representations using `LabelEncoder`. This is necessary as most machine learning algorithms require numerical input.
*   **Feature Selection**: A consistent set of numerical features (`Age`, `NetMonthlyIncome`, `Credit_Score`, `Total_TL`, `Tot_Missed_Pmnt`, `CC_utilization`, `Time_With_Curr_Empr`) is selected for both clustering and predictive modeling.
*   **Feature Scaling**: `StandardScaler` is applied to the selected features. This transforms the data such that it has a mean of 0 and a standard deviation of 1. Scaling is vital for distance-based algorithms like K-Means and DBSCAN, preventing features with larger numerical ranges from dominating the distance calculations.

## 4. Clustering Comparison
Customer segmentation is performed using three unsupervised clustering algorithms, and their performance is evaluated using the Silhouette Score. The goal is to identify natural groupings within the customer data based on their financial behavior and demographics.

### 4.1 K-Means Clustering
*   **Algorithm**: K-Means partitions data into `k` distinct clusters, where each data point belongs to the cluster with the nearest mean (centroid). It is an iterative algorithm that aims to minimize the sum of squared distances between data points and their assigned cluster centroids.
*   **Implementation**: `KMeans(n_clusters=3, random_state=42)` is used, assuming three inherent customer segments (low, medium, high risk). The `random_state` ensures reproducibility.
*   **Evaluation**: The Silhouette Score measures how similar an object is to its own cluster compared to other clusters. A higher score indicates better-defined clusters.

### 4.2 DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
*   **Algorithm**: DBSCAN groups together points that are closely packed together, marking as outliers points that lie alone in low-density regions. It does not require specifying the number of clusters beforehand.
*   **Implementation**: `DBSCAN(eps=1.5, min_samples=5)` is used. `eps` defines the maximum distance between two samples for one to be considered as in the neighborhood of the other, and `min_samples` is the number of samples in a neighborhood for a point to be considered as a core point.
*   **Evaluation**: Silhouette Score is used, but with a check to ensure more than one cluster is formed, as DBSCAN can sometimes identify all points as noise or a single cluster.

### 4.3 Agglomerative Clustering (Hierarchical)
*   **Algorithm**: Agglomerative clustering is a type of hierarchical clustering that builds a hierarchy of clusters from individual data points. It starts with each data point as a single cluster and then iteratively merges the closest pairs of clusters until the desired number of clusters is reached.
*   **Implementation**: `AgglomerativeClustering(n_clusters=3)` is used to form three clusters.
*   **Evaluation**: Silhouette Score is used to assess the quality of the hierarchical clusters.

### 4.4 Best Model Selection
The clustering algorithm yielding the highest Silhouette Score is identified as the best model for customer segmentation. In this project, K-Means typically performs well due to the nature of the simulated data, providing a clear separation of customer risk profiles.

## 5. Predictive Modeling: Random Forest Classifier
After segmenting customers, a supervised machine learning model is trained to predict the `Approved_Flag` (risk category) based on the preprocessed financial and demographic features.

### 5.1 Algorithm: Random Forest
*   **Ensemble Learning**: Random Forest is an ensemble learning method that operates by constructing a multitude of decision trees during training. For classification tasks, it outputs the class that is the mode of the classes (classification) or mean prediction (regression) of the individual trees.
*   **Robustness**: It is highly robust to overfitting, handles high-dimensional data effectively, and provides insights into feature importance.
*   **Implementation**: `RandomForestClassifier(n_estimators=100, random_state=42)` is used. `n_estimators` specifies the number of trees in the forest, and `random_state` ensures reproducibility.

### 5.2 Training and Evaluation
*   **Data Splitting**: The dataset is split into training (80%) and testing (20%) sets using `train_test_split` to evaluate the model's performance on unseen data.
*   **Metrics**: The model's performance is assessed using:
    *   **Accuracy**: The proportion of correctly classified instances.
    *   **Classification Report**: Provides precision, recall, and F1-score for each class, offering a more nuanced view of performance, especially for imbalanced datasets.

### 5.3 Feature Importance
Random Forest inherently provides a measure of feature importance, indicating which features contribute most significantly to the model's predictions. This helps in understanding the underlying drivers of credit risk.

## 6. Model Persistence for Flask Application
To enable the Flask web application to make predictions without retraining the models every time, the trained models and preprocessing tools are saved to disk:

*   **`rf_model.pkl`**: The trained `RandomForestClassifier` model.
*   **`scaler.pkl`**: The `StandardScaler` object, essential for transforming new input data consistently with the training data.
*   **`le_target.pkl`**: The `LabelEncoder` used for the target variable, allowing the web app to convert numerical predictions back into human-readable risk categories (P1-P4).

These `.pkl` files are binary representations of the Python objects, saved using `joblib.dump()`, and are loaded by the `app.py` using `joblib.load()`.

## 7. Flask Web Application (`app.py`)
The `app.py` file sets up a simple web interface using the Flask framework. Its primary functions are:

*   **File Upload**: Allows users to upload a CSV file containing new customer data.
*   **Data Processing**: The uploaded CSV is read, and the `scaler` (loaded from `scaler.pkl`) transforms the input features.
*   **Prediction**: The `rf_model` (loaded from `rf_model.pkl`) makes predictions on the scaled data. The `le_target` (loaded from `le_target.pkl`) then converts these numerical predictions into the `Approved_Flag` categories.
*   **Results Display and Download**: The predicted risk categories are displayed in a table on a web page, and the user can download the results as a new CSV file.

This architecture ensures that the complex machine learning pipeline is encapsulated within a user-friendly web interface, making the credit risk assessment tool accessible and practical. 
