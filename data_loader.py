"""
Data loader module for MNIST dataset
"""
import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical


def load_mnist_data(normalize=True):
    """
    Load and preprocess MNIST dataset
    
    Parameters:
    -----------
    normalize : bool
        Whether to normalize pixel values to [0, 1] range
    
    Returns:
    --------
    tuple : (X_train, y_train, X_test, y_test)
        Training and testing data
    """
    print("Loading MNIST dataset...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    # Normalize pixel values
    if normalize:
        X_train = X_train.astype('float32') / 255.0
        X_test = X_test.astype('float32') / 255.0
    else:
        X_train = X_train.astype('float32')
        X_test = X_test.astype('float32')
    
    # Flatten images
    X_train = X_train.reshape(-1, 28*28)
    X_test = X_test.reshape(-1, 28*28)
    
    # One-hot encode labels
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    print("Data loaded and preprocessed successfully!")
    
    return X_train, y_train, X_test, y_test


def get_dataset_info():
    """Get information about MNIST dataset"""
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    print("\n=== MNIST Dataset Information ===")
    print(f"Total training samples: {len(X_train)}")
    print(f"Total testing samples: {len(X_test)}")
    print(f"Image shape: {X_train[0].shape}")
    print(f"Number of classes: {len(np.unique(y_train))}")
    print(f"Pixel value range: {X_train.min()} to {X_train.max()}")
