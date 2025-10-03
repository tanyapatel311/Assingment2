#-------------------------------------------------------------------------
# AUTHOR: Tanya Patel
# FILENAME: naive_bayes.py
# SPECIFICATION: Train Gaussian Naive Bayes and print test predictions with confidence >= 0.75
# FOR: CS 4210- Assignment #2
# TIME SPENT: 1 hour
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.naive_bayes import GaussianNB
import pandas as pd

dbTraining = []
dbTest = []

#Reading the training data using Pandas
df = pd.read_csv('weather_training.csv')
for _, row in df.iterrows():
    dbTraining.append(row.tolist())

#Transform the original training features to numbers and add them to the 4D array X.
#For instance Sunny = 1, Overcast = 2, Rain = 3, X = [[3, 1, 1, 2], [1, 3, 2, 2], ...]]
# Expected order per row: [Day, Outlook, Temperature, Humidity, Wind, PlayTennis]
outlook_map     = {"Sunny": 1, "Overcast": 2, "Rain": 3}
temperature_map = {"Hot": 1, "Mild": 2, "Cool": 3}
humidity_map    = {"High": 1, "Normal": 2}
wind_map        = {"Weak": 1, "Strong": 2}

X = []
for row in dbTraining:
    _, outlook, temperature, humidity, wind, _ = row
    X.append([
        outlook_map[outlook],
        temperature_map[temperature],
        humidity_map[humidity],
        wind_map[wind],
    ])

#Transform the original training classes to numbers and add them to the vector Y.
#For instance Yes = 1, No = 2, so Y = [1, 1, 2, 2, ...]
label_map = {"Yes": 1, "No": 2}
inv_label_map = {v: k for k, v in label_map.items()}
Y = [label_map[row[-1]] for row in dbTraining]

#Fitting the naive bayes to the data using smoothing
clf = GaussianNB()
clf.fit(X, Y)

#Reading the test data using Pandas
df = pd.read_csv('weather_test.csv')
for _, row in df.iterrows():
    dbTest.append(row.tolist())

#Printing the header os the solution
print("Day Outlook Temperature Humidity Wind PlayTennis Confidence")

#Use your test samples to make probabilistic predictions. For instance: clf.predict_proba([[3, 1, 2, 1]])[0]
for row in dbTest:
    # Some test files include the label as the 6th column; slice to first 5 fields (features only)
    day, outlook, temperature, humidity, wind = row[:5]

    # Skip rows that contain unseen categories not present in training encodings
    if outlook not in outlook_map or temperature not in temperature_map or humidity not in humidity_map or wind not in wind_map:
        continue

    x_test = [[
        outlook_map[outlook],
        temperature_map[temperature],
        humidity_map[humidity],
        wind_map[wind],
    ]]

    proba = clf.predict_proba(x_test)[0]
    best_idx = proba.argmax()
    pred_label = inv_label_map[clf.classes_[best_idx]]
    confidence = proba[best_idx]

    if confidence >= 0.75:
        print(f"{day} {outlook} {temperature} {humidity} {wind} {pred_label} {confidence:.2f}")
