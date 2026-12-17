import numpy  as np
from neural_networks import Hidden_Layer_NN
import matplotlib.pyplot as plt

# Each column represents one training example
X = np.array([
    [0, 0, 1, 1], 
    [0, 1, 0, 1],
    [0, 1, 0, 1]
    ], dtype=float)

# correct labels
 
y = np.array([
    [0, 0, 1, 1]
], dtype=float)

# print("X shape:", X.shape)
# print("y shape:", y.shape)

model = Hidden_Layer_NN(0.1, 10000)

model.train_model(X, y)

X1 = np.array([
    [1, 0, 0, 1], 
    [1, 0, 1, 0]
    ], dtype=float)

# correct labels
 
y1 = np.array([
    [0, 0, 1, 1]
], dtype=float)

A_2 = model.prediction(X)

# A_1, A_2 = model.forward_prop(X)

# print("Recomputed cost:", model.cost_function(A_2, y))
print(A_2 == y)
if model.cost_history is None:
    raise ValueError("Initialized Cost")
print("Last recorded cost:", model.cost_history[0, -1])

print(model.cost_history)

# plt.plot(np.ravel(model.cost_history))
plt.plot(model.cost_history)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("XOR Neural Network Training Cost")
plt.grid(True)
plt.show()