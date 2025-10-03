#-------------------------------------------------------------------------
# AUTHOR: Tanya Patel
# FILENAME: knn.py
# SPECIFICATION: LOO-CV error rate for 1NN
# FOR: CS 4210- Assignment #2
# TIME SPENT: 1 hour
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd

#Reading the data in a csv file using pandas
db = []
df = pd.read_csv('email_classification.csv')
for _, row in df.iterrows():
    db.append(row.tolist())

error_count = 0   # counter for misclassified points

#Loop your data to allow each instance to be your test set
for i in range(len(db)):

    #Add the training features to the 20D array X removing the instance that will be used for testing in this iteration.
    #For instance, X = [[1, 2, 3, 4, 5, ..., 20]].
    #Convert each feature value to float to avoid warning messages
    X = []
    Y = []
    for j in range(len(db)):
        if j != i:
            X.append([float(v) for v in db[j][:-1]])   # features
            Y.append(db[j][-1])                        # class label

    #Transform the original training classes to numbers and add them to the vector Y.
    #Do not forget to remove the instance that will be used for testing in this iteration.
    #For instance, Y = [1, 2, ,...].
    #Convert each feature value to float to avoid warning messages
    #already transformed features to float above, and Y now contains the class labels


    #Store the test sample of this iteration in the vector testSample
    testSample = [float(v) for v in db[i][:-1]]
    testLabel  = db[i][-1]

    #Fitting the knn to the data using k = 1 and Euclidean distance (L2 norm)
    clf = KNeighborsClassifier(n_neighbors=1, metric='euclidean')
    clf.fit(X, Y)

    #Use your test sample in this iteration to make the class prediction. For instance:
    #class_predicted = clf.predict([[1, 2, 3, 4, 5, ..., 20]])[0]
    class_predicted = clf.predict([testSample])[0]

    #Compare the prediction with the true label of the test instance to start calculating the error rate.
    if class_predicted != testLabel:
        error_count += 1

#Print the error rate
error_rate = error_count / len(db)
print(f"The 1NN LOO-CV error rate: {error_rate:.4f}")
