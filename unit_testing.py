import numpy as np
from logistic_regression_tests import Hidden_Layer_NN

X = np.array([
    [0, 0, 1, 1],
    [0, 1, 0, 1]
])

y = np.array([[0, 1, 1, 0]])

print("X:", X.shape)
print("y:", y.shape)

model = Hidden_Layer_NN()


# Initializing the weights and bias before testing

model.initialize_param()


# Testing Forward propagation
def forward_prop_test():
    
    A_1, A_2 = model.forward_prop(X)

    print("A_1", A_1)
    print("A_1 shape: ", A_1.shape)

    print("A_2", A_2)
    print("A_2 shape: ", A_2.shape)
