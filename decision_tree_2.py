#-------------------------------------------------------------------------
# AUTHOR: Tanya Patel
# FILENAME: decision_tree_2.py
# SPECIFICATION: Implementation of a decision tree classifier to predict contact lens prescription
# FOR: CS 4210- Assignment #2
# TIME SPENT: 30 minutes
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn import tree
import pandas as pd
from sklearn.metrics import accuracy_score

dataSets = ['contact_lens_training_1.csv', 'contact_lens_training_2.csv', 'contact_lens_training_3.csv']

#Reading the test data in a csv file using pandas
dbTest = []
df_test = pd.read_csv('contact_lens_test.csv')
for _, row in df_test.iterrows():
    dbTest.append(row.tolist())

for ds in dataSets:
    dbTraining = []
    X = []
    Y = []

    #Reading the training data in a csv file using pandas
    db_train = pd.read_csv(ds)
    dbTraining = [row.tolist() for _, row in db_train.iterrows()]

    #Transform the original categorical training features to numbers and add to the 4D array X.
    #For instance Young = 1, Prepresbyopic = 2, Presbyopic = 3, X = [[1, 1, 1, 1], [2, 2, 2, 2], ...]]
    age_map = {"Young": 0, "Prepresbyopic": 1, "Presbyopic": 2}
    spectacle_map = {"Myope": 0, "Hypermetrope": 1}
    astig_map = {"No": 0, "Yes": 1}
    tear_map = {"Reduced": 0, "Normal": 1}
    class_map = {"No": 0, "Yes": 1}
    
    
    #Transform the original categorical training classes to numbers and add to the vector Y.
    #For instance Yes = 1 and No = 2, Y = [1, 1, 2, 2, ...]
    for row in dbTraining:
        age, spec, astig, tear, label = row[0], row[1], row[2], row[3], row[4]
        X.append([age_map[age], spectacle_map[spec], astig_map[astig], tear_map[tear]])
        Y.append(class_map[label])

    #Loop your training and test tasks 10 times here
    accuracies = []
    for i in range (10):
        # fitting the decision tree to the data using entropy as your impurity measure and maximum depth = 5
        clf = tree.DecisionTreeClassifier(criterion="entropy", max_depth = 5, random_state=i)
        clf = clf.fit(X, Y)
        
        #Read the test data and add this data to dbTest
        #This is already done at the top
        y_true = []
        y_pred = []

        for data in dbTest:
            #Transform the features of the test instances to numbers following the same strategy done during training,
            #and then use the decision tree to make the class prediction. For instance: class_predicted = clf.predict([[3, 1, 2, 1]])[0]
            #where [0] is used to get an integer as the predicted class label so that you can compare it with the true label
            age, spec, astig, tear, label = data[0], data[1], data[2], data[3], data[4]
            x_test = [[age_map[age], spectacle_map[spec], astig_map[astig], tear_map[tear]]]
            class_predicted = clf.predict(x_test)[0]
            y_pred.append(class_predicted)
            y_true.append(class_map[label])

            #Compare the prediction with the true label (located at data[4]) of the test instance to start calculating the accuracy.
            accuracy = accuracy_score(y_true, y_pred)
            accuracies.append(accuracy)

    #Find the average of this model during the 10 runs (training and test set)
    avg_acc = sum(accuracies) / len(accuracies)

    #Print the average accuracy of this model during the 10 runs (training and test set).
    #Your output should be something like that: final accuracy when training on contact_lens_training_1.csv: 0.2
    print(f"Final accuracy when training on {ds}: {avg_acc:.3f}")
