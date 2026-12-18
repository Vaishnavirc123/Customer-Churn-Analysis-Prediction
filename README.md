
# Customer Churn Analysis & Prediction

## Project Overview
Customer Churn Analysis & Prediction is a data analytics and machine learning project that identifies customers who are likely to leave a company's services.

The project uses Python, SQL, Machine Learning, Power BI, and Streamlit to analyze customer behavior and predict churn.

## Problem Statement
Customer churn is a major challenge for businesses. Losing customers can affect revenue and business growth. This project analyzes customer data to identify churn patterns and predict customers who may leave.

## Objectives
- Analyze customer churn patterns.
- Identify factors influencing customer churn.
- Perform customer segmentation.
- Build machine learning models to predict churn.
- Create an interactive Power BI dashboard.
- Develop a Streamlit web application for churn prediction.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SQL
- Power BI
- Streamlit
- PyCharm

## Dataset
IBM Telco Customer Churn Dataset.

- 7,043 customer records
- 21 original columns
- Customer information, services, contract details, charges, and churn status.

## Project Workflow
1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Customer Segmentation
5. SQL Analysis
6. Machine Learning Model Training
7. Model Comparison and Evaluation
8. Power BI Dashboard Development
9. Streamlit Web Application

## Machine Learning
Models evaluated:
- Logistic Regression
- Random Forest
- Gradient Boosting

The best-performing model was saved for customer churn prediction.

## Key Insights
- New customers have a higher churn rate than long-term customers.
- Month-to-month contract customers show higher churn.
- Customers with longer contracts have lower churn rates.
- Higher monthly charges are associated with higher churn.

## Dashboard
An interactive Power BI dashboard was created to visualize:
- Total Customers
- Churned Customers
- Churn Rate
- Retention Rate
- Monthly Revenue at Risk
- Customer churn patterns

## Streamlit Application
The application allows users to:
- Enter customer details.
- Predict whether a customer is likely to churn.
- View the predicted churn probability.

## How to Run the Project

Install dependencies:

pip install -r requirements.txt

Run the Streamlit application:

streamlit run dashboard/app.py

## Project Structure

Customer_Churn_Analysis/
- dashboard/
- dataset/
- models/
- reports/
- notebooks/
- sql/
- customer_segmentation.py
- eda_analysis.py
- load_dataset.py
- main.py
- model_comparison.py
- model_evaluation.py
- model_training.py
- sql_analysis.py
- requirements.txt
- README.md

## Conclusion
This project demonstrates how data analytics and machine learning can help businesses understand customer behavior, identify churn risks, and support customer retention strategies.
