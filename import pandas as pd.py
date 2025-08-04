import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# Load dataset
da = pd.read_csv(r"C:\Users\KAJAL K NAIR\Downloads\diabetes.csv")

# Split the dataset
X = da.drop("Outcome", axis=1)
y = da["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    stratify=y,
    random_state=66
)

# Logistic Regression
logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train, y_train)

print("Logistic Regression - Training set score: {:.3f}".format(logreg.score(X_train, y_train)))
print("Logistic Regression - Test set score: {:.3f}".format(logreg.score(X_test, y_test)))

# Logistic Regression prediction for new test input
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
testdata_df = pd.DataFrame([[1, 100, 70, 45, 200, 32, 0.158, 53]], columns=columns)

logreg_result = logreg.predict(testdata_df)
print(f"Logistic Regression prediction for test data: {logreg_result}")
if logreg_result[0] == 1:
    print("Logistic Regression Result: Patient is Diabetic")
else:
    print("Logistic Regression Result: Patient is Non-Diabetic")

# Precision score
y_pred = logreg.predict(X_test)
precision = precision_score(y_test, y_pred)
print(f"Precision: {precision:.2f}")

# KNN Classifier
knn = KNeighborsClassifier(n_neighbors=9)
knn.fit(X_train, y_train)

print('KNN accuracy (training data): {:.2f}'.format(knn.score(X_train, y_train)))
print('KNN accuracy (test data): {:.2f}'.format(knn.score(X_test, y_test)))

# Predict using KNN
result = knn.predict(testdata_df)
print(f"KNN prediction for test data: {result}")
if result[0] == 1:
    print("KNN Result: Patient is Diabetic")
else:
    print("KNN Result: Patient is Non-Diabetic")

    # Decision Tree
dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)
print("Decision Tree accuracy (training): {:.2f}".format(dt.score(X_train, y_train)))
print("Decision Tree accuracy (test): {:.2f}".format(dt.score(X_test, y_test)))

dt_result = dt.predict(testdata_df)
print(f"Decision Tree prediction for test data: {dt_result}")
print("Decision Tree Result:", "Patient is Diabetic" if dt_result[0] == 1 else "Patient is Non-Diabetic")

# Random Forest
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
print("Random Forest accuracy (training): {:.2f}".format(rf.score(X_train, y_train)))
print("Random Forest accuracy (test): {:.2f}".format(rf.score(X_test, y_test)))

rf_result = rf.predict(testdata_df)
print(f"Random Forest prediction for test data: {rf_result}")
print("Random Forest Result:", "Patient is Diabetic" if rf_result[0] == 1 else "Patient is Non-Diabetic")

# SVM
svm = SVC()
svm.fit(X_train, y_train)
print("SVM accuracy (training): {:.2f}".format(svm.score(X_train, y_train)))
print("SVM accuracy (test): {:.2f}".format(svm.score(X_test, y_test)))

svm_result = svm.predict(testdata_df)
print(f"SVM prediction for test data: {svm_result}")
print("SVM Result:", "Patient is Diabetic" if svm_result[0] == 1 else "Patient is Non-Diabetic")

# Naive Bayes
nb = GaussianNB()
nb.fit(X_train, y_train)
print("Naive Bayes accuracy (training): {:.2f}".format(nb.score(X_train, y_train)))
print("Naive Bayes accuracy (test): {:.2f}".format(nb.score(X_test, y_test)))

nb_result = nb.predict(testdata_df)
print(f"Naive Bayes prediction for test data: {nb_result}")
print("Naive Bayes Result:", "Patient is Diabetic" if nb_result[0] == 1 else "Patient is Non-Diabetic")

# Gradient Boosting
gb = GradientBoostingClassifier()
gb.fit(X_train, y_train)
print("Gradient Boosting accuracy (training): {:.2f}".format(gb.score(X_train, y_train)))
print("Gradient Boosting accuracy (test): {:.2f}".format(gb.score(X_test, y_test)))

gb_result = gb.predict(testdata_df)
print(f"Gradient Boosting prediction for test data: {gb_result}")
print("Gradient Boosting Result:", "Patient is Diabetic" if gb_result[0] == 1 else "Patient is Non-Diabetic")
