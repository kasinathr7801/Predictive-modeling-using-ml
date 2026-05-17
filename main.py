# Predictive Modeling Using Machine Learning

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# -----------------------------
# STEP 1 - CREATE DATASET
# -----------------------------

data = {
    'Hours_Studied': [1,2,3,4,5,6,7,8,9,10],
    'Pass': [0,0,0,0,1,1,1,1,1,1]
}

df = pd.DataFrame(data)

print("DATASET")
print(df)

# -----------------------------
# STEP 2 - SPLIT DATA
# -----------------------------

X = df[['Hours_Studied']]
y = df['Pass']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# STEP 3 - TRAIN MODEL
# -----------------------------

model = LogisticRegression()

model.fit(X_train, y_train)

# -----------------------------
# STEP 4 - TEST MODEL
# -----------------------------

y_pred = model.predict(X_test)

# -----------------------------
# STEP 5 - ACCURACY
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY")
print(accuracy)

# -----------------------------
# STEP 6 - CONFUSION MATRIX
# -----------------------------

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot()

plt.title("Confusion Matrix")

plt.show()

# -----------------------------
# STEP 7 - CUSTOM PREDICTION
# -----------------------------

hours = [[5]]

prediction = model.predict(hours)

print("\nPREDICTION RESULT")

if prediction[0] == 1:
    print("Student will PASS")
else:
    print("Student will FAIL")
    