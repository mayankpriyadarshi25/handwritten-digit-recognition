"""
Training script for Handwritten Digit Recognition Model
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_mnist_data
from model import build_advanced_model, get_callbacks, print_model_summary


def plot_training_history(history, save_path='models/training_history.png'):
    """
    Plot and save training history
    
    Parameters:
    -----------
    history : keras.callbacks.History
        Training history object
    save_path : str
        Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    
    # Accuracy plot
    ax1.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Loss plot
    ax2.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nTraining history plot saved to {save_path}")
    plt.close()


def main():
    """Main training function"""
    print("=" * 60)
    print("HANDWRITTEN DIGIT RECOGNITION - TRAINING")
    print("=" * 60)
    
    # Load data
    print("\n[Step 1] Loading Data...")
    X_train, y_train, X_test, y_test = load_mnist_data(normalize=True)
    
    # Build model
    print("\n[Step 2] Building Model...")
    model = build_advanced_model(input_size=784, output_size=10)
    print_model_summary(model)
    
    # Get callbacks
    print("\n[Step 3] Setting Up Callbacks...")
    callbacks = get_callbacks(model_name='digit_recognition')
    
    # Train model
    print("\n[Step 4] Training Model...")
    print("-" * 60)
    history = model.fit(
        X_train, y_train,
        batch_size=128,
        epochs=50,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )
    
    # Plot training history
    print("\n[Step 5] Saving Results...")
    plot_training_history(history)
    
    # Save final model
    model.save('models/digit_recognition_final.h5')
    print("Model saved to models/digit_recognition_final.h5")
    
    # Evaluate on test set
    print("\n[Step 6] Evaluating on Test Set...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED!")
    print("=" * 60)
    
    return model, history


if __name__ == "__main__":
    model, history = main()
