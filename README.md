# EX-NO.-4a-MACHINE-LEARNING-MODEL-LINEAR-REGRESSION
## AIM
To predict house prices using regression models and compare the performance of different machine learning regression models based on RMSE, MAE, and R².
1.Machine Learning:Machine Learning is used to learn patterns from existing data and make predictions. 
•	Regression is a supervised learning technique used to predict continuous numerical values. 
•	In this experiment, regression models are used to predict the price of a house. 
•	The dataset contains house-related features such as: 
o	square_feet 
o	num_rooms 
o	age 
o	distance_to_city(km) 
•	The target variable is: 
o	price 
## DATASET DESCRIPTION
•	Dataset: House Price Dataset 
•	Problem: Predict house price. 
•	Features (X): 
o	square_feet – size of the house. 
o	num_rooms – number of rooms. 
o	age – age of the house in years. 
o	distance_to_city(km) – distance from the city centre. 
•	Target (y): 
o	price – continuous house price. 
## PROBLEM STATEMENT
•	Develop a machine learning model to predict house prices. 
•	Use house characteristics as input. 
•	Train different regression models. 
•	Compare their prediction performance. 
•	Select the better-performing model based on evaluation metrics. 
## REGRESSION MODELS USED
The uploaded notebook compares the following models:
1.	Linear Regression 
2.	Ridge Regression 
3.	Lasso Regression 
4.	ElasticNet Regression 
5.	Polynomial Regression 
6.	Decision Tree Regressor 
7.	Random Forest Regressor 
8.	Gradient Boosting Regressor 
9.	Support Vector Regressor (SVR) 
10.	K-Nearest Neighbors (KNN) Regressor
# PROGRAM   
```python
from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. Load and explore dataset
df = pd.read_csv('/content/drive/My Drive/house_datasets.csv')

print("Dataset Information:")
df.info()
print("\nDataset Shape:", df.shape)
print("\nStatistical Summary:\n", df.describe())
print("\nMissing Values:\n", df.isnull().sum())

# 2. Data visualization
df.hist(figsize=(12, 8))
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

features = ['square_feet', 'num_rooms', 'age', 'distance_to_city(km)']

for f in features:
    plt.figure(figsize=(6, 4))
    plt.scatter(df[f], df['price'])
    plt.xlabel(f)
    plt.ylabel('Price')
    plt.title(f + ' vs Price')
    plt.show()

plt.figure(figsize=(6, 4))
sns.boxplot(y=df['price'])
plt.title("Price Outliers")
plt.show()

# 3. Remove outliers
lower = df['price'].quantile(0.01)
upper = df['price'].quantile(0.99)

df = df[df['price'].between(lower, upper)]
print("Shape after removing outliers:", df.shape)

# 4. Features and target
X = df[features]
y = df['price']

print("\nFeatures:\n", X.head())
print("\nTarget:\n", y.head())

# 5. Split and scale dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", X_train.shape)
print("\nTesting Data:", X_test.shape)

sc = StandardScaler()
Xtr = sc.fit_transform(X_train)
Xte = sc.transform(X_test)

print("\nFeature Scaling Completed")

# 6. Evaluation function
def evaluate(pred):
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)
    return rmse, mae, r2

# 7. Baseline model
baseline = np.full(len(y_test), y_train.mean())
rmse, mae, r2 = evaluate(baseline)

print("\nBaseline Model")
print("RMSE:", rmse)
print("MAE:", mae)
print("R2:", r2)

# 8. Regression models
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(),
    'Lasso Regression': Lasso(),
    'ElasticNet': ElasticNet(),
    'Polynomial Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42),
    'SVR': SVR(C=100, gamma=0.1),
    'KNN': KNeighborsRegressor()
}

# 9. Polynomial features
poly = PolynomialFeatures(degree=2)
Xtr_poly = poly.fit_transform(Xtr)
Xte_poly = poly.transform(Xte)

# 10. Training and prediction
results = []
predictions = {}

for name, model in models.items():

    if name == 'Polynomial Regression':
        a, b = Xtr_poly, Xte_poly

    elif name in ['Decision Tree', 'Random Forest', 'Gradient Boosting']:
        a, b = X_train, X_test

    else:
        a, b = Xtr, Xte

    model.fit(a, y_train)
    pred = model.predict(b)

    predictions[name] = pred
    results.append([name, *evaluate(pred)])

# 11. Model comparison
results_df = pd.DataFrame(
    results, columns=['Model', 'RMSE', 'MAE', 'R2']
).sort_values('RMSE')

print("\nMODEL COMPARISON")
print(results_df)

# 12. Actual vs predicted graphs
for name, pred in predictions.items():
    plt.figure(figsize=(6, 4))
    plt.scatter(y_test, pred)
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title(name + " - Actual vs Predicted")
    plt.show()

# 13. Residual plots
for name, pred in predictions.items():
    plt.figure(figsize=(6, 4))
    plt.scatter(pred, y_test - pred)
    plt.axhline(y=0, linestyle='--')
    plt.xlabel("Predicted Price")
    plt.ylabel("Residuals")
    plt.title(name + " - Residual Plot")
    plt.show()

# 14. Feature importance
for name in ['Random Forest', 'Gradient Boosting']:

    importance = pd.DataFrame({
        'Feature': features,
        'Importance': models[name].feature_importances_
    }).sort_values('Importance', ascending=False)

    print("\n" + name + " Feature Importance:")
    print(importance)

    if name == 'Random Forest':
        plt.figure(figsize=(8, 5))
        plt.bar(importance['Feature'], importance['Importance'])
        plt.xlabel("Features")
        plt.ylabel("Importance")
        plt.title("Random Forest Feature Importance")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

# 15. RMSE comparison graph
plt.figure(figsize=(10, 6))
plt.bar(results_df['Model'], results_df['RMSE'])
plt.xlabel("Models")
plt.ylabel("RMSE")
plt.title("RMSE Comparison of Regression Models")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()
```
# OUTPUT
<img width="1257" height="608" alt="Screenshot 2026-12-21 010258" src="https://github.com/user-attachments/assets/e420e0d7-b2f6-41e6-ad39-fa90b9de984e" />
<img width="356" height="375" alt="Screenshot 2026-12-21 010312" src="https://github.com/user-attachments/assets/a377dec9-8033-4894-84eb-ae377cfe6a92" />
<img width="1507" height="692" alt="Screenshot 2026-12-21 010329" src="https://github.com/user-attachments/assets/5dd3382a-ebd0-4a27-a73d-dd61df92ff2f" />
<img width="707" height="803" alt="Screenshot 2026-12-21 010354" src="https://github.com/user-attachments/assets/fc61311e-c095-4fe5-b6c9-09b9e5ac99ed" />
<img width="608" height="805" alt="Screenshot 2026-12-21 010405" src="https://github.com/user-attachments/assets/7f75a669-7464-457e-bf0c-e0aab46cd6dd" />
<img width="587" height="786" alt="Screenshot 2026-12-21 010414" src="https://github.com/user-attachments/assets/2a284416-c528-4c54-ac76-dc4fcc0dfe60" />
<img width="612" height="758" alt="Screenshot 2026-12-21 010427" src="https://github.com/user-attachments/assets/e6c0f896-3aef-46d4-b914-0f72a0986082" />
<img width="635" height="696" alt="Screenshot 2026-12-21 010437" src="https://github.com/user-attachments/assets/205c73e2-817a-4b0b-aeda-c960f74942dc" />
<img width="582" height="787" alt="Screenshot 2026-12-21 010447" src="https://github.com/user-attachments/assets/2d148f5e-40d2-4ce1-9136-81c371175256" />
<img width="583" height="781" alt="Screenshot 2026-12-21 010456" src="https://github.com/user-attachments/assets/895a6424-a2fc-4168-924e-b38c41802bc1" />
<img width="588" height="790" alt="Screenshot 2026-12-21 010505" src="https://github.com/user-attachments/assets/0adf0662-16f1-4703-9606-ce2a4f379e5e" />
<img width="577" height="785" alt="Screenshot 2026-12-21 010512" src="https://github.com/user-attachments/assets/6f9a084b-5cda-4926-a8cc-195bd92093b0" />
<img width="566" height="787" alt="Screenshot 2026-12-21 010521" src="https://github.com/user-attachments/assets/15ba2ab6-cebd-40e5-928c-087c60f0fb62" />
<img width="572" height="788" alt="Screenshot 2026-12-21 010533" src="https://github.com/user-attachments/assets/5c4dc389-9396-4c0b-b8a7-5d1c42dc33e2" />
<img width="572" height="778" alt="Screenshot 2026-12-21 010541" src="https://github.com/user-attachments/assets/71170b12-4842-418c-ac09-baaf61eee75a" />
<img width="596" height="776" alt="Screenshot 2026-12-21 010549" src="https://github.com/user-attachments/assets/143a3697-b71b-4595-a952-cc936694ee7b" />
<img width="592" height="792" alt="Screenshot 2026-12-21 010559" src="https://github.com/user-attachments/assets/31f6ef39-b5f8-4170-ad72-c851988a13ea" />
<img width="600" height="515" alt="Screenshot 2026-12-21 010607" src="https://github.com/user-attachments/assets/4510f7be-d17a-4d45-967b-fd67b20202f3" />
<img width="798" height="613" alt="Screenshot 2026-12-21 010616" src="https://github.com/user-attachments/assets/ce65bf05-b03b-41ad-a95c-9a65261be987" />
<img width="982" height="608" alt="Screenshot 2026-12-21 010623" src="https://github.com/user-attachments/assets/06a100f6-cd1b-49b7-b322-c2e47503ab16" />


OUTPUT LINK: https://colab.research.google.com/drive/19GJkgCJKQppv7dffOv5ZPQ0sJNzNPpMQ#scrollTo=7BZvQiby6Zce




## RESULT
Thus, Linear Regression and other regression models were successfully applied for house price prediction, and their performance was compared using standard regression evaluation metrics.
