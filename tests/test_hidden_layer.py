import numpy as np
from neural_networks import Hidden_Layer_NN

X1 = np.array([
    [0, 0, 1, 1], 
    [1, 1, 1, 0],
    [0, 1, 0, 0]], 
    dtype = float)

X2 = np.array([
    [0, 0, 0, 0, 1, 1, 1, 1], 
    [0, 0, 0, 1, 1, 1, 0, 0],
    [0, 0, 1, 1, 0, 0, 1, 1],
    [0, 1, 0, 1, 0, 1, 0, 1]], 
    dtype = float)



y1 = np.array([1, 0, 0, 1])
y2 = np.array([0, 1, 1, 1, 0, 1, 0, 1])

def test_initialize_parameters_three_features():
    #Correct weight and bias dimensions
    
    #Arrange 
    
    model1 = Hidden_Layer_NN(0.1, 1000)   
      
    
    #Act 
    model1.initialize_param(X1)
   
    
    assert model1.bias_1 is not None
    assert model1.bias_2 is not None
    assert model1.Weights_1 is not None
    assert model1.Weights_2 is not None
   
    
    #Assert
    assert model1.Weights_1.shape == (2, 3)
    assert model1.Weights_2.shape == (1, 2)
    assert model1.bias_1.shape == (2, 1)
    assert model1.bias_2.shape == (1, 1)
    
        
def test_initialize_parameters_four_features():
    model2 = Hidden_Layer_NN(0.1, 1000)
     
    model2.initialize_param(X2)
    
    assert model2.bias_1 is not None
    assert model2.bias_2 is not None
    assert model2.Weights_1 is not None
    assert model2.Weights_2 is not None
    
    assert model2.Weights_1.shape == (2, 4)
    assert model2.Weights_2.shape == (1, 2)
    assert model2.bias_1.shape == (2, 1)
    assert model2.bias_2.shape == (1, 1)
    
def test_forward_propagation():
    # Correct activation dimension and values
    # Arrange
    model1 = Hidden_Layer_NN(0.1, 1000, 2)   

    #Act
    a_1, a_2 = model1.forward_prop(X1)
    
    
    
    #Assert
    assert model1.Weights_1 is not None
    assert model1.Weights_2 is not None
    assert model1.bias_1 is not None
    assert model1.bias_2 is not None
    assert a_1.shape == (2, 4)
    assert a_2.shape == (1, 4)
    
def test_backward_propagation():
    #correct gradient dimensions and values
    pass

def test_update_parameters():
    #Parameters are updatted correctly
    pass

def test_cost_function():
    #Correct and finit cost value
    pass
def test_predict():
    # Correct prediction dimension and classes
    pass

def test_training():
    #Cost decreases during training (integration test)
    pass


