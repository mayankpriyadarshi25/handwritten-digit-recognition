"""
Neural Network Model for Handwritten Digit Recognition
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import os


def build_simple_model(input_size=784, output_size=10):
    """
    Build a simple feedforward neural network
    
    Parameters:
    -----------
    input_size : int
        Input dimension (28*28 for MNIST)
    output_size : int
        Number of output classes (10 digits)
    
    Returns:
    --------
    model : keras.Sequential
        Compiled model
    """
    model = Sequential([
        layers.Dense(128, activation='relu', input_shape=(input_size,)),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.1),
        layers.Dense(output_size, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def build_advanced_model(input_size=784, output_size=10):
    """
    Build an advanced neural network with batch normalization
    
    Parameters:
    -----------
    input_size : int
        Input dimension (28*28 for MNIST)
    output_size : int
        Number of output classes (10 digits)
    
    Returns:
    --------
    model : keras.Sequential
        Compiled model
    """
    model = Sequential([
        layers.Dense(256, activation='relu', input_shape=(input_size,)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.1),
        
        layers.Dense(output_size, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_callbacks(model_name='model'):
    """
    Get training callbacks
    
    Parameters:
    -----------
    model_name : str
        Name for the checkpoint file
    
    Returns:
    --------
    list : List of callbacks
    """
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            f'models/{model_name}_best.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    return callbacks


def print_model_summary(model):
    """Print model architecture summary"""
    print("\n=== Model Architecture ===")
    model.summary()
    
    total_params = model.count_params()
    print(f"\nTotal Parameters: {total_params:,}")
