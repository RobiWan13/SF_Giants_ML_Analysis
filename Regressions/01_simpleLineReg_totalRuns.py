# -*- coding: utf-8 -*-
"""
Created on Mon May  4 16:34:06 2026

@author: RobiWan
"""

from pybaseball import statcast
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
#Data download
data=statcast(start_dt="2026-03-25",end_dt="2026-05-03")

#Preprocessing data
filtered_data= data[((data["home_team"]=="SF") | (data["away_team"]=="SF")) & (data["description"]=="hit_into_play")]
filtered_data= filtered_data[["game_pk","launch_speed","bat_score","home_team",
                              "away_team","inning_topbot"]]
filtered_data["batting_team"]=np.where((filtered_data["inning_topbot"]=="Bot"),
                                       filtered_data["home_team"],filtered_data["away_team"])
filtered_data= filtered_data[filtered_data["batting_team"]=="SF"]
#Grouping data
grouped_data = filtered_data.groupby(by="game_pk")
grouped_data = grouped_data.agg({'launch_speed':"mean", 'bat_score': 'max'}).reset_index()

grouped_data.columns=["Game_id","avg_launch_speed","total_runs"]
grouped_data= grouped_data.dropna(subset=['avg_launch_speed'])

#linear regresion 
#split data
x=grouped_data[["avg_launch_speed"]]
y=grouped_data[["total_runs"]]
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=0)

#Train Model
regression=LinearRegression()
regression.fit(x_train,y_train)

#predict test data
y_pred=regression.predict(x_test)
r2=regression.score(x_test, y_test)
#graph of training data
plt.scatter(x_train, y_train, color='red')
plt.plot(x_train, regression.predict(x_train), color='blue')
plt.title("Train Data: Total Runs vs Avg Launch Speed \n SF Giants")
plt.xlabel("Avg Launch Speed")
plt.ylabel("Total Runs")
plt.savefig("Train_Data.png")
plt.show()

#graph of test data
plt.scatter(x_test, y_test, color='red')
plt.plot(x_test, y_pred, color='blue')
plt.text(x_test.min(), y_test.max(), f"R² = {r2:.3f}")
plt.title("Test Data: Total Runs vs Avg Launch Speed \n SF Giants")
plt.xlabel("Avg Launch Speed")
plt.ylabel("Total Runs")
plt.savefig("Test_Data.png")
plt.show()
