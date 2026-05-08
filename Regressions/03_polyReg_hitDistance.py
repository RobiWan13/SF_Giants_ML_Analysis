# -*- coding: utf-8 -*-
"""
Created on Mon May  4 22:09:47 2026

@author: RobiWan
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
#Data processing
data=pd.read_csv("statcastData2026_0325to0503.csv")
data["team_batting"]=np.where((data["inning_topbot"]=="Bot"),
                              data["home_team"],data["away_team"])
#Filtered Data
filtered_data=data[(data["team_batting"]=="SF") & 
                   (data["description"]=="hit_into_play")]
#how manny runners in base
filtered_data["rib"]=filtered_data[["on_3b","on_2b","on_1b"]].notna().sum(axis=1)
filtered_data=filtered_data[["game_pk", "hit_distance_sc","launch_speed",
                             "launch_angle","rib","outs_when_up",
                             "release_speed","pitch_type", "bat_score"]]

#treatment of dummies variables

dummy_data=pd.get_dummies(filtered_data, columns=['rib','outs_when_up','pitch_type'],
                          drop_first=True)
dummies = dummy_data.iloc[:,6:]
#Rules for groupping
agg_rules={
    'hit_distance_sc': 'mean',
    'launch_speed': 'mean',
    'launch_angle': 'mean',
    'release_speed': 'mean',
    'bat_score': 'max'
    }

for col in dummies:
    agg_rules[col] = 'mean'
    
#Final grouping
grouped_data=dummy_data.groupby('game_pk').agg(agg_rules)

#Multiple Linear Regression

#Split Data
y=grouped_data.pop("bat_score")
grouped_data["bat_score"]=y
x=grouped_data.iloc[:,:-1]

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=0)

#Training model
regression=LinearRegression()
regression.fit(x_train,y_train)

#Predict data
y_pred=regression.predict(x_test)
print(regression.score(x_test, y_test))

#Backward Eliminatio
SL=0.05
num_var=len(x.columns)

variables = x.columns.tolist()
while len(variables) > 0:

    x_const = sm.add_constant(x[variables])
    model = sm.OLS(y, x_const).fit()
        

    p_values = model.pvalues.drop('const')
    max_p_value = p_values.max()
        
    if max_p_value > SL:
        excluded_variable = p_values.idxmax()
        variables.remove(excluded_variable)
        print(f"Deleting: {excluded_variable} (P-value: {max_p_value:.4f})")
    else:
        break

print("\nVariables that explain the model:", variables)
print(model.summary())

import matplotlib.pyplot as plt
import seaborn as sns

# Extraer métricas del modelo final
r2 = model.rsquared
adj_r2 = model.rsquared_adj

# Generar predicciones
y_pred = model.predict(sm.add_constant(x[variables]))

plt.figure(figsize=(10, 6))
sns.scatterplot(x=y, y=y_pred, color='orange', edgecolor='black', alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2) # Identity line

# Añadir etiqueta con métricas (R-squared)
stats_text = f'$R^2$: {r2:.3f}\nAdj. $R^2$: {adj_r2:.3f}'
plt.gca().text(0.05, 0.95, stats_text, transform=plt.gca().transAxes, 
               fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))

plt.title('Model Validation: Actual vs. Predicted Runs (SF Giants)', fontsize=14)
plt.xlabel('Actual Runs (bat_score)', fontsize=12)
plt.ylabel('Model Predictions', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig("modelValidation_actualVsPred.png")
plt.show()
