import numpy as np

class LogisticRegression:
    def __init__(self, learning_rate= 0.0001, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
    
    #Sigmoid function definition
    def sigmoid(self, z):
        # z = np.clip(z, -500, 500)
        return 1/(1 + np.exp(-z))     
    
    
    #Training the model using gradient descent
    def fit(self, X, y):


        self.weights = np.zeros((X.shape[0], 1))
        self.bias = float(0)

        z_test = np.dot(self.weights.T, X)

        print("Test multiplication:", z_test)
        print("NaN count:", np.isnan(z_test).sum())

    # Continue with training loop
        
        # We initialize the weights and bias to zeros
        self.weights = np.zeros((X.shape[0],1))
        self.bias = float(0)
    
        # We have to iterate over the number of iterations to update the weights and bias
        for i in range(self.n_iterations):
            print("ITERATION NUMBER:", i)
            a = self.forward_propagation(X) #Forward propagation
            
            cost = self.compute_cost(a, y) #Cost function calculation
            print(cost)
            
            dw, db = self.backward_propagation(X, a, y) #Backward propagation
            
            #Update parameters
   
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            # print("weights and bias: ", self.weights, self.bias)
         
      
    # Prediction function  
    def predict(self, X):
        a = self.forward_propagation(X)
        
        return (a >= 0.5).astype(int)
        
        
    def backward_propagation(self, X, a, y):
        dz = a - y
        dw = 1/X.shape[0] * np.dot(X, dz.T)
        db = 1/X.shape[0] * np.sum(dz)
        
        return dw, db    
    
    # Forw propagation 
    def forward_propagation(self, X):
        if self.weights is None or self.bias is None:
            raise ValueError("Weights and bias must be initialized before forward propagation.")
        z = np.dot(self.weights.T, X) + self.bias
        
        a = self.sigmoid(z)
        
        return a
    
    # Cost function 
    def compute_cost(self, a, y):
        m = y.size
        a = np.clip(a, 1e-15, 1 - 1e-15)
        
        cost = -(1/m) * np.sum( y * np.log(a) + (1-y) * np.log(1-a))
        
        return cost 
    
    
class Shallow_NN:
    def __init__(self, learning_rate=0.001,  n_iterations=1000):
        self.learnin_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
    
    # def tanh(self)