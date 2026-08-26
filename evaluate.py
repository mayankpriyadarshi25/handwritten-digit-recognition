"""
Evaluation script for Handwritten Digit Recognition Model
"""
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.datasets import mnist
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


def load_and_prepare_data():
    """Load and prepare MNIST test data"""
    (_, _), (X_test, y_test) = mnist.load_data()
    X_test = X_test.astype('float32') / 255.0
    X_test = X_test.reshape(-1, 28*28)
    y_test_encoded = to_categorical(y_test, 10)
    return X_test, y_test, y_test_encoded


def evaluate_model(model_path='models/digit_recognition_final.h5'):
    """
    Evaluate model performance
    
    Parameters:
    -----------
    model_path : str
        Path to the saved model
    """
    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    # Load model
    print("\nLoading model...")
    model = load_model(model_path)
    
    # Load data
    print("Loading test data...")
    X_test, y_test, y_test_encoded = load_and_prepare_data()
    
    # Evaluate
    print("\nEvaluating model on test set...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test_encoded, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Get predictions
    print("\nGenerating predictions...")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Classification report
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=[str(i) for i in range(10)]))
    
    # Confusion matrix
    print("\nGenerating confusion matrix visualization...")
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10))
    plt.title('Confusion Matrix - Handwritten Digit Recognition', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('models/confusion_matrix.png', dpi=150, bbox_inches='tight')
    print("Confusion matrix saved to models/confusion_matrix.png")
    plt.close()
    
    # Per-class accuracy
    print("\n" + "=" * 60)
    print("PER-CLASS ACCURACY")
    print("=" * 60)
    per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
    for digit, accuracy in enumerate(per_class_accuracy):
        print(f"Digit {digit}: {accuracy*100:.2f}%")
    
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    evaluate_model()
