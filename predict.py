"""
Prediction script for single digit images
"""
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist
import cv2


def predict_digit(image, model):
    """
    Predict digit from image
    
    Parameters:
    -----------
    image : np.ndarray
        Image array (28x28)
    model : keras.Model
        Trained model
    
    Returns:
    --------
    tuple : (predicted_digit, confidence, all_probabilities)
    """
    # Preprocess image
    image = image.astype('float32') / 255.0
    image = image.reshape(1, -1)
    
    # Predict
    probabilities = model.predict(image, verbose=0)[0]
    predicted_digit = np.argmax(probabilities)
    confidence = probabilities[predicted_digit]
    
    return predicted_digit, confidence, probabilities


def visualize_prediction(image, predicted_digit, confidence, probabilities):
    """
    Visualize prediction with confidence scores
    
    Parameters:
    -----------
    image : np.ndarray
        Image array (28x28)
    predicted_digit : int
        Predicted digit
    confidence : float
        Confidence score
    probabilities : np.ndarray
        Probabilities for all classes
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Image
    ax1.imshow(image, cmap='gray')
    ax1.set_title(f'Predicted: {predicted_digit} (Confidence: {confidence*100:.2f}%)', 
                  fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    # Probabilities
    ax2.bar(range(10), probabilities, color=['green' if i == predicted_digit else 'skyblue' 
                                               for i in range(10)])
    ax2.set_xlabel('Digit')
    ax2.set_ylabel('Probability')
    ax2.set_title('Prediction Probabilities', fontsize=12, fontweight='bold')
    ax2.set_xticks(range(10))
    ax2.set_ylim([0, 1])
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    return fig


def main():
    """Main prediction function"""
    print("=" * 60)
    print("HANDWRITTEN DIGIT PREDICTION")
    print("=" * 60)
    
    # Load model
    print("\nLoading model...")
    model = load_model('models/digit_recognition_final.h5')
    
    # Load sample test images
    print("Loading test images from MNIST...")
    (_, _), (X_test, y_test) = mnist.load_data()
    
    # Make predictions on random samples
    num_samples = 5
    sample_indices = np.random.choice(len(X_test), num_samples, replace=False)
    
    print(f"\nMaking predictions on {num_samples} random test images...")
    print("-" * 60)
    
    for i, idx in enumerate(sample_indices):
        image = X_test[idx]
        true_label = y_test[idx]
        
        predicted_digit, confidence, probabilities = predict_digit(image, model)
        
        print(f"\nSample {i+1}:")
        print(f"  True Label: {true_label}")
        print(f"  Predicted: {predicted_digit}")
        print(f"  Confidence: {confidence*100:.2f}%")
        print(f"  Correct: {'✓' if predicted_digit == true_label else '✗'}")
        
        # Visualize
        fig = visualize_prediction(image, predicted_digit, confidence, probabilities)
        plt.savefig(f'models/prediction_sample_{i+1}.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Visualization saved to models/prediction_sample_{i+1}.png")
    
    print("\n" + "=" * 60)
    print("PREDICTIONS COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
