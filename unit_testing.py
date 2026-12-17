import numpy as np
from neural_networks import Hidden_Layer_NN

X = np.array([
    [0, 0, 1, 1],
    [0, 1, 0, 1]
])

y = np.array([[0, 1, 1, 0]])

print("X:", X.shape)
print("y:", y.shape)

model = Hidden_Layer_NN()


# Initializing the weights and bias before testing

model.initialize_param(X)


# Testing Forward propagation
def forward_prop_test():
    
    A_1, A_2 = model.forward_prop(X)

    print("A_1", A_1)
    print("A_1 shape: ", A_1.shape)

    print("A_2", A_2)
    print("A_2 shape: ", A_2.shape)
    
def backward_prop_test():
    A_1, A_2 = model.forward_prop(X)
    print("A_1", A_1)
    print("A_1 shape: ", A_1.shape)
    
    print("A_2", A_2)
    print("A_2 shape: ", A_2.shape)
    
    dW_1, dW_2, db_1, db_2 = model.backward_prop(A_1, A_2, X, y)
    print("dW_1", dW_1)
    print("dW_1 shape: ", dW_1.shape)

    print("db_1", db_1)
    print("db_1 shape: ", db_1.shape)
    
    print("dW_2", dW_2)
    print("dW_2 shape: ", dW_2.shape)

    print("db_2", db_2)
    print("db_2 shape: ", db_2.shape)
    
# forward_prop_test()
backward_prop_test()
