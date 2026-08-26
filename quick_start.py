"""
Quick start guide for the Handwritten Digit Recognition project
"""

import sys
sys.path.insert(0, '.')

def print_banner():
    """Print welcome banner"""
    print("=" * 70)
    print(" " * 15 + "HANDWRITTEN DIGIT RECOGNITION")
    print(" " * 20 + "Quick Start Guide")
    print("=" * 70)
    print()

def show_menu():
    """Display main menu"""
    print("\nWhat would you like to do?")
    print("-" * 70)
    print("1. Train the model (requires ~5-10 minutes)")
    print("2. Evaluate the trained model on test set")
    print("3. Make predictions on sample images")
    print("4. View project information")
    print("5. Exit")
    print("-" * 70)

def run_option(choice):
    """Run selected option"""
    if choice == '1':
        from train import main as train_main
        train_main()
    
    elif choice == '2':
        from evaluate import evaluate_model
        evaluate_model()
    
    elif choice == '3':
        from predict import main as predict_main
        predict_main()
    
    elif choice == '4':
        show_info()
    
    elif choice == '5':
        print("\nThank you for using Handwritten Digit Recognition!")
        print("Goodbye! 👋")
        sys.exit(0)
    
    else:
        print("Invalid choice! Please try again.")

def show_info():
    """Show project information"""
    info = """
    PROJECT: Handwritten Digit Recognition System
    
    DESCRIPTION:
    A machine learning model that recognizes handwritten digits (0-9)
    from the MNIST dataset using a deep neural network.
    
    TECH STACK:
    - Python 3.8+
    - TensorFlow 2.13+
    - Keras
    - NumPy
    - Matplotlib
    - scikit-learn
    
    MODEL ARCHITECTURE:
    - Input: 784 features (28x28 flattened image)
    - Hidden Layers: 4 dense layers (256, 128, 64, 32 neurons)
    - Batch Normalization & Dropout for regularization
    - Output: 10 classes (digits 0-9)
    
    EXPECTED PERFORMANCE:
    - Training Accuracy: ~99.5%
    - Test Accuracy: ~98%+
    
    FILES:
    - data_loader.py: Load and preprocess MNIST data
    - model.py: Neural network architecture
    - train.py: Training script
    - evaluate.py: Model evaluation
    - predict.py: Make predictions
    
    QUICK START:
    1. Install dependencies: pip install -r requirements.txt
    2. Run this script: python quick_start.py
    3. Choose option 1 to train the model
    4. Choose option 2 or 3 for evaluation/predictions
    """
    print(info)

def main():
    """Main function"""
    print_banner()
    
    print("Welcome! This is an interactive interface for the")
    print("Handwritten Digit Recognition project.")
    print()
    print("Make sure you have installed all dependencies:")
    print("  pip install -r requirements.txt")
    print()
    
    while True:
        show_menu()
        choice = input("\nEnter your choice (1-5): ").strip()
        run_option(choice)
        print()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user.")
        print("Goodbye! 👋")
    except Exception as e:
        print(f"\nError occurred: {str(e)}")
        print("Make sure all dependencies are installed: pip install -r requirements.txt")
