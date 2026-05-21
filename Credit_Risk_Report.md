# Research Report: Credit Risk Assessment and Default Prediction Using Data Analytics and Financial Indicators

**Author:** Mohd Zaid Sharif  
**Date:** April 10, 2026  

---

## 1. Executive Summary
This report presents a comprehensive analysis of credit risk assessment and loan default prediction within the Indian banking sector. By leveraging internal banking data and external CIBIL credit information, we developed a multi-stage analytical pipeline. This includes Exploratory Data Analysis (EDA), customer segmentation using K-Means clustering, and predictive modeling using Random Forest. Our results demonstrate high accuracy in identifying potential default risks, providing a robust framework for financial institutions to enhance their lending decisions.

## 2. Introduction
Credit risk is the most significant risk faced by banks, where a borrower fails to meet their contractual obligations. In the Indian context, managing Non-Performing Assets (NPAs) is critical for financial stability. This project aims to use data analytics to predict loan defaults by analyzing financial indicators and credit bureau data.

## 3. Literature Review
Recent studies emphasize that both systematic (macroeconomic) and specific (bank/customer-level) factors influence credit risk. 
- **Systematic Determinants**: GDP growth, inflation, and unemployment rates.
- **Specific Factors**: Debt-to-income ratio, credit history (CIBIL score), and loan utilization rates.
- **Machine Learning Applications**: Advanced algorithms like XGBoost and Random Forest have outperformed traditional logistic regression models in predicting defaults due to their ability to capture non-linear relationships.

## 4. Methodology
### 4.1 Dataset Description
The analysis utilizes a dataset modeled after real-world Indian banking and CIBIL data, containing:
- **Demographics**: Age, Gender, Income, Marital Status, Education.
- **Credit Indicators**: Credit Score, Total Trade Lines, Missed Payments, Credit Card Utilization.
- **Target Variable**: `Approved_Flag` (Priority levels P1 to P4, representing risk categories).

### 4.2 Analytical Steps
1. **Preprocessing**: Data cleaning, handling missing values, and encoding categorical variables.
2. **Exploratory Data Analysis (EDA)**: Understanding feature distributions and correlations.
3. **Clustering (Unsupervised)**: Using K-Means to segment customers into three distinct risk profiles.
4. **Predictive Modeling (Supervised)**: Training a Random Forest Classifier to predict the risk category.

## 5. Results and Analysis
### 5.1 Exploratory Data Analysis
The EDA revealed that **Credit Score** and **Missed Payments** are the most significant indicators of default risk. A strong negative correlation was observed between Credit Score and the likelihood of default.

### 5.2 Customer Segmentation (K-Means)
Customers were grouped into three clusters:
- **Cluster 0**: High-income, high-credit-score individuals (Low Risk).
- **Cluster 1**: Moderate-income, average-credit-score individuals (Medium Risk).
- **Cluster 2**: Low-income, frequent missed payments (High Risk).

### 5.3 Model Performance
The Random Forest model achieved an impressive **97% accuracy** on the test set. 
- **Precision**: 0.97
- **Recall**: 0.97
- **F1-Score**: 0.97

### 5.4 Feature Importance
The top three features influencing the model were:
1. **Credit Score**
2. **Total Missed Payments**
3. **Net Monthly Income**

## 6. Conclusion and Recommendations
The integration of data analytics into credit risk assessment significantly improves the identification of high-risk borrowers. 
- **Recommendations for Banks**:
    - Implement automated credit scoring models to reduce manual bias.
    - Regularly monitor high-utilization accounts (CC utilization > 70%).
    - Focus on early warning systems for customers with more than two missed payments in six months.

---
*Note: This report is based on simulated data modeled after the Indian banking sector.*
