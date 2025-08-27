import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

import numpy
import pandas

import matplotlib
import seaborn

data = pandas.read_csv("student-mat.csv")

encoder = LabelEncoder()

for column in data.columns:
    data[column] = encoder.fit_transform(data[column])

model = RandomForestClassifier()

x_data = data.drop(["G3", "G2", "G1"], axis="columns")
y_data = data["G3"]

x_train, x_test, y_train, y_test = train_test_split(x_data, y_data, test_size=0.2)\

model.fit(x_train, y_train)

y_preds = model.predict(x_test)

print(classification_report(y_test, y_preds))

matrix = confusion_matrix(y_test, y_preds)

seaborn.heatmap(matrix)

matplotlib.pyplot.show()