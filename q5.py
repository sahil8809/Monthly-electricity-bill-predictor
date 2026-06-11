
import pandas as pd
data = {
    "unit" : [120,150,180,210,240,270,300,330,360],
    "AC_count" : [1,1,1,2,2,2,3,3,3],
    "house_area" : [400,500,600,700,800,900,1000,1100,1200],
    "bill" : [500,1000,1500,2000,2500,3000,3500,4000,4500]
}
df = pd.DataFrame(data)

#data cleaning
print(df.info())
print(df.isnull().sum())

# Feature and Labelled data
X = df[['unit','AC_count','house_area']] #Feature data
y = df['bill'] # Labelled data

#train and test data
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X, y, test_size=0.2 ,random_state=1)

#model import 
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train,y_train)    #train on both data feature and label

#new data
unit = int(input("Enter unit of electricty :"))
no_AC = int(input("Enter number of AC :"))
house_area = int(input("Enter area of house :"))

new_data = [[unit,no_AC,house_area]]
prediction = model.predict(new_data)
print("predicted price : ", round(prediction[0],2))

from sklearn.metrics import r2_score, mean_squared_error
y_pred = model.predict(X_test)
print("Accuracy :",r2_score(y_test,y_pred))
print("MSE",mean_squared_error(y_test,y_pred))