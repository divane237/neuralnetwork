from ucimlrepo import fetch_ucirepo, list_available_datasets 
from neural_networks import LogisticRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
# fetch dataset 
breast_cancer = fetch_ucirepo(id=17)

X = breast_cancer["data"]["features"]
y = breast_cancer["data"]["targets"]

# list_available_datasets() # Check which datasets can be imported

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

#
# WE NEED TO PREPROCESS THE DIFFERENT DATASET FIRST
# LABELS ARE M = malignant and B = Benign
#
# Assume M to be 1 (True) and B to be 0 (False)

y_test_binary = (y_test == "M").astype(int).to_numpy().T
y_train_binary = (y_train == "M").astype(int).to_numpy().T
X_train = X_train.T
X_test = X_test.T

# # Create the model
# model = LogisticRegression(
#     learning_rate=0.001,
#     n_iterations=10000
# )


# print("Shapes:", X_train.shape, y_test_binary.shape)

# Train the model
# model.fit(X_train, y_train_binary)

# Make predictions on unseen data
# y_predicted = model.predict(X_test)

# Calculate accuracy
# accuracy = np.mean(y_predicted == y_test_binary)

# print("Accuracy:", accuracy)

