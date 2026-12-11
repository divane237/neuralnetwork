from ucimlrepo import fetch_ucirepo
from logistic_regression_tests import LogisticRegression
from sklearn.model_selection import train_test_split
import numpy as np
# fetch dataset 
breast_cancer = fetch_ucirepo(id=17)


X = breast_cancer["data"]["features"]
y = breast_cancer["data"]["targets"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

print(X_train.shape)
print(X_test.shape)
print(X.shape)



# Original training labels
# print(y_train.shape)

# # Boolean conversion
# y_binary = (y_train == "M")
# print(y_binary.shape)

# # Integer conversion
# y_binary = y_binary.astype(int)
# print(y_binary.shape)

# # NumPy conversion
# y_binary = y_binary.to_numpy()
# print(y_binary.shape)

# # Flattening
# y_binary = y_binary.flatten()
# print(y_binary.shape)


# value_counts()
# print(y_train_binary)
# print(y_train_binary.value_counts())
# print(y_train_binary.shape)
# print(y_train_binary.dtypes)


# print(y_train.head())
# print(y_train.value_counts())
# print(y_train.shape)
# print(y_train.dtypes)


# print(X_train.head())
# print(X_train.shape)
# print(X.isnull().sum())
# print(X_train.dtypes)

