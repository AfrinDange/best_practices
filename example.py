import pytest


def mean_squared_error(y_true, y_pred):
    """Calculate the mean squared error between true and predicted values."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be of the same length.")
    return sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / len(y_true)


def accuracy_score(y_true, y_pred):
    """Calculate accuracy classification score."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be of equal length.")
    correct = sum(yt == yp for yt, yp in zip(y_true, y_pred))
    return correct / len(y_true)


# Single line comment

"""
    Multiline comment
"""

"""
   Multiline comment
"""


def test_mean_squared_error():

    y_true = [1, 2, 3]
    y_pred = [1, 2, 3]
    """
    Test cases - mean_squared_error (similar to multiplication)

    input ->    y_true (actual values) = [1 2 3]
                y_pred (predicted values) = [1 2 3]   
                
    actual MSE = [(1 - 1)^2 + (2 - 2)^2 + (3 - 3)^2]/3  = 0 
    
    predicted output -> mean_squared_error(y_true, y_pred)

    assert predicted_output == actual MSE    
    
    multiply(2, 4) (y_true, y_pred)
    output 8 (error)
    
    Test case - II
    y_pred = [0 0 0]
    actual MSE = [(1 - 0)^2 + (2 - 0)^2 + (3 - 0)^2]/3  = 14 / 3 
    

    """

    # test case I
    assert mean_squared_error(y_true, y_pred) == 0

    # test case II
    y_pred = [0, 0, 1]
    assert mean_squared_error(y_true, y_pred) == pytest.approx(14 / 3)

    with pytest.raises(ValueError):
        mean_squared_error([1, 2], [1])


def test_accuracy_score():
    y_true = [1, 0, 1, 1]
    y_pred = [1, 0, 0, 1]

    # test case I
    assert accuracy_score(y_true, y_pred) == 0.75

    with pytest.raises(ValueError):
        accuracy_score([1, 0], [0])
