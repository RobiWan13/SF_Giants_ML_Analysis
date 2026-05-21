# -*- coding: utf-8 -*-
"""
Created on Thu May  7 20:15:23 2026

@author: RobiWan
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

#Preprocessing
data=pd.read_csv("statcastData2026_0325to0503.csv")
data["team_batting"]=np.where((data["inning_topbot"]=="Bot"),
                              data["home_team"],
                              data["away_team"])

#Filtering SF Giants batting data
filtered_data=data[(data["team_batting"]=="SF") & (data["description"]=="hit_into_play") ]
#Selectiing launch_angle and hit_distance
filtered_data=filtered_data[["launch_angle","hit_distance_sc"]].sort_values(by="launch_angle")

#Nan processing
imputer=SimpleImputer(missing_values=np.nan,strategy="mean")
imputer.fit(filtered_data.iloc[:,0:2])
filtered_data.iloc[:,0:2]=imputer.transform(filtered_data.iloc[:,0:2])

#Split of the dataset
x=filtered_data.iloc[:,0:1].values
y=filtered_data.iloc[:,1:2].values

x_train, x_test, y_train, y_test=train_test_split(x,y, test_size=0.2, random_state=0)

#Trainning the model
degree = 3
polynomial=PolynomialFeatures(degree)
x_poly=polynomial.fit_transform(x_train)

regression=LinearRegression()
regression.fit(x_poly,y_train)
r2=regression.score(polynomial.fit_transform(x_test), y_test)
x_range = np.linspace(x.min(), x.max(), 100).reshape(-1, 1)
#Graph trainning data of the model
plt.scatter(x_test, y_test, color='red', label="Test Samples")
plt.plot(x_range, regression.predict(polynomial.fit_transform(x_range)), color='blue',
         label="Polynomial Fit")
stats_text = f'$R^2$: {r2:.3f}\nDegree: {degree}'
plt.gca().text(0.05, 0.95, stats_text, transform=plt.gca().transAxes, 
               fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
plt.title("Polynomial Regression of Batted Ball Distance\n Launch Angle vs Hit Distance (SF Giants)")
plt.xlabel("Launch Angle (°)")
plt.ylabel("Hit Distance (ft)")
plt.legend()
plt.savefig("launchAngleVsHitDistance.png")
plt.show()
