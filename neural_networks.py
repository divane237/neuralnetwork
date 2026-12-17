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
    
    
class Hidden_Layer_NN:
    def __init__(self, learning_rate=0.001,  n_iterations=1000, hidden_neurons=2):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.Weights_1= None
        self.Weights_2 = None 
        self.bias_1 = None
        self.bias_2 = None
        self.hidden_neurons = hidden_neurons
        self.cost_history = None
        
    def initialize_param(self, X):
        self.Weights_1 = np.random.rand(self.hidden_neurons, X.shape[0])
        self.Weights_2 = np.random.rand(1, self.hidden_neurons)
        self.bias_1 = np.zeros((self.hidden_neurons, 1))
        self.bias_2 = np.zeros((1, 1))
        self.cost_history = np.zeros((1, self.n_iterations))
        
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    
    def tanh(self, x): 
        return ((np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x)))
    
    def train_model(self, X, y):
        # We initialize our weights and bias
        self.initialize_param(X)
        
        # Perform Forward Prop, Calculate cost and backward prop
        for i in range(self.n_iterations):
            A_1, A_2 = self.forward_prop(X)
            
            cost = self.cost_function(A_2, y)
            
            if self.cost_history is None:
                raise ValueError("Initialize the cost matrix")
            
            self.cost_history[0, i]  = cost 
            
            dWeight_1, dWeight_2, dbias_1, dbias_2 = self.backward_prop(A_1, A_2, X, y)
            
            self.Weights_1 -= self.learning_rate * dWeight_1
            self.Weights_2 -= self.learning_rate * dWeight_2
            self.bias_1 -= self.learning_rate * dbias_1
            self.bias_2 -= self.learning_rate * dbias_2
            
        
    def forward_prop(self, X):
        # w1 and b1 linearize to give z of layer 1
        if self.Weights_1 is None or self.Weights_2 is None or self.bias_1 is None or self.bias_2 is None:
            self.initialize_param(X)
            assert self.Weights_1 is not None
            assert self.Weights_2 is not None
            assert self.bias_1 is not None
            assert self.bias_2 is not None

        
        # Hidden layer operation
        Z_1 = np.dot(self.Weights_1,  X) + self.bias_1
        
        A_1 = self.tanh(Z_1)
       
        # Now we perform activation of our output using our hidden layer
        
        Z_2 = np.dot(self.Weights_2, A_1) + self.bias_2
        
        A_2 = self.sigmoid(Z_2)
        
        return A_1, A_2
        
        
    def backward_prop(self, A_1, A_2, X, y):
        
        if self.Weights_2 is None:
            raise ValueError("Initialized Weight 2 before performing backward propagation")
        # First we perform the first backward step
        m = y.shape[1]
        dZ_2 = A_2 - y
        
        dA_1 = np.dot(self.Weights_2.T, dZ_2)
        
        dZ_1 = dA_1 * (1 - A_1**2)
        
        # Gradient of the sigmoid (output) layer
        dWeight_2 = (1 / m) * np.dot(dZ_2, A_1.T)
        db_2 =  (1 / m) * np.sum(dZ_2, axis=1, keepdims=True )
        
        
        # Weights and bias from hidden layer
        dWeight_1 = (1 / m) * np.dot(dZ_1, X.T) 
        
        db_1 = (1 / m) * np.sum(dZ_1, axis=1, keepdims=True)
        
        return dWeight_1, dWeight_2, db_1, db_2
    
    
    def prediction(self, X):
        
        A_1, A_2 = self.forward_prop(X)
        
        print(A_2)
        
        return (A_2 >= 0.5).astype(int)
    
    def cost_function(self, a_2, y):
        # Loss function = - [yloga + (1-y)log(1-a)]
        # cost function is the average of this matrix, since the output is a 1xm, we can use y.size 
        
        m = y.shape[1]
        
        # We have have to have a tend to 0 or 1 and never approach 1 because log0 is INF
        
        a_2 = np.clip(a_2, 1e-10, 1-1e-10)
        
        cost = ( -1 / m ) * np.sum(y * np.log(a_2) + (1-y) * np.log(1-a_2) )
        
        
        
        return cost