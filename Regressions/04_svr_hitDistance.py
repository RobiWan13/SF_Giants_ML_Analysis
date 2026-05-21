# -*- coding: utf-8 -*-
"""
Created on Tue May 12 23:42:43 2026

@author: RobiWan
"""


import pandas as pd
import numpy as np
from sklearn.svm import SVR
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
## Support Vector Regression applied to SF Giants 2026
 
data=pd.read_csv("statcastData2026_0325to0503.csv")
data["team_batting"]=np.where((data["inning_topbot"]=="Bot"),
                              (data["home_team"]),
                              (data["away_team"]))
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
#variable scaler
sc_x=StandardScaler()
sc_y=StandardScaler()
x_train=sc_x.fit_transform(x_train)
y_train=sc_y.fit_transform(y_train.reshape(-1,1))
x_test=sc_x.fit_transform(x_test)
y_test=sc_y.fit_transform(y_test.reshape(-1,1))

#Creating the model
regression=SVR(kernel="rbf")
regression.fit(x_train,y_train.ravel())    
r2=regression.score(x_test, y_test)
#Showing data

x_range = np.linspace(x.min(), x.max(), 300).reshape(-1, 1)
x_range= sc_x.transform(x_range)
y_pred= regression.predict(x_range)
y_pred= sc_y.inverse_transform(y_pred.reshape(-1, 1))

plt.scatter(sc_x.inverse_transform(x_test),sc_y.inverse_transform(y_test),color='blue', label="test samples")
plt.plot(sc_x.inverse_transform(x_range), y_pred, color='red', label="SVR Fit")
stats_text = f'$R^2$: {r2:.3f}'
plt.gca().text(0.05, 0.95, stats_text, transform=plt.gca().transAxes, 
               fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
plt.title("SV Regression of Batted Ball Distance\n Launch Angle vs Hit Distance (SF Giants)")
plt.xlabel("Launche Angle (°)")
plt.ylabel ("Hit Distance (ft)")
plt.legend()
plt.savefig("04_launchAngleVsHitDistance.png")
plt.show()
