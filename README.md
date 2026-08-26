# Handwritten Digit Recognition System

A machine learning project implementing a deep neural network for classifying handwritten digits using the MNIST dataset.

## Project Overview

This project develops a robust neural network model to accurately recognize handwritten digits (0-9) from the MNIST dataset. The system trains, validates, and evaluates the model using advanced deep learning techniques with TensorFlow and Keras.

### Key Features
- **Deep Neural Network Architecture**: Multi-layer feedforward network with batch normalization
- **Advanced Training Techniques**: Early stopping, learning rate reduction, model checkpointing
- **Comprehensive Evaluation**: Classification reports, confusion matrices, per-class accuracy
- **Data Visualization**: Training history plots and prediction visualizations
- **Easy-to-use Prediction API**: Simple interface for making predictions on new digit images

## Tech Stack

- **Python 3.8+**
- **TensorFlow 2.13+**
- **Keras**
- **NumPy**
- **Matplotlib**
- **scikit-learn**
- **Pillow**

## Installation

### 1. Clone or Download the Project
```bash
cd HandwrittenDigitRecognition
```

### 2. Create Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## Project Structure

```
HandwrittenDigitRecognition/
├── data/                          # Dataset storage
├── models/                        # Trained models and outputs
│   ├── digit_recognition_final.h5
│   ├── digit_recognition_best.h5
│   ├── training_history.png
│   └── confusion_matrix.png
├── notebooks/                     # Jupyter notebooks (optional)
├── data_loader.py                # MNIST data loading and preprocessing
├── model.py                      # Neural network model definitions
├── train.py                      # Training script
├── evaluate.py                   # Model evaluation script
├── predict.py                    # Prediction script
├── requirements.txt              # Project dependencies
└── README.md                     # This file
```

## Usage

### 1. Training the Model

Run the training script to train the neural network on MNIST data:

```bash
python train.py
```

**What happens:**
- Downloads MNIST dataset (if not cached)
- Preprocesses and normalizes the data
- Builds and trains the neural network
- Saves the best model based on validation accuracy
- Generates training history visualizations

**Expected Output:**
- Training takes ~5-10 minutes depending on system
- Final test accuracy: ~98-99%

### 2. Evaluating the Model

Evaluate the trained model on the test set:

```bash
python evaluate.py
```

**Outputs:**
- Test loss and accuracy
- Classification report (precision, recall, F1-score per digit)
- Confusion matrix visualization
- Per-class accuracy for each digit

### 3. Making Predictions

Run predictions on random test images:

```bash
python predict.py
```

**Outputs:**
- Predictions on 5 random test images
- Confidence scores and probability distributions
- Visualization of predictions compared to true labels

## Model Architecture

```
Input Layer: 784 neurons (28x28 flattened image)
    ↓
Dense Layer: 256 neurons + ReLU + Batch Norm + Dropout(0.3)
    ↓
Dense Layer: 128 neurons + ReLU + Batch Norm + Dropout(0.2)
    ↓
Dense Layer: 64 neurons + ReLU + Batch Norm + Dropout(0.2)
    ↓
Dense Layer: 32 neurons + ReLU + Batch Norm + Dropout(0.1)
    ↓
Output Layer: 10 neurons + Softmax (digit classes 0-9)
```

### Model Parameters
- **Total Parameters**: ~180,000+
- **Optimizer**: Adam (learning_rate=0.001)
- **Loss Function**: Categorical Crossentropy
- **Metrics**: Accuracy

## Performance Metrics

Expected performance after training:
- **Training Accuracy**: ~99.5%
- **Validation Accuracy**: ~98.5%
- **Test Accuracy**: ~98%+

Per-digit accuracy typically ranges from 97-99% depending on the digit's complexity.

## MNIST Dataset

**Dataset Information:**
- **Training Samples**: 60,000
- **Testing Samples**: 10,000
- **Image Size**: 28×28 pixels (grayscale)
- **Number of Classes**: 10 (digits 0-9)
- **Pixel Values**: 0-255 (normalized to 0-1)

## Key Techniques Used

### 1. **Batch Normalization**
   - Normalizes layer inputs
   - Improves training stability and convergence

### 2. **Dropout Regularization**
   - Prevents overfitting
   - Improves generalization to unseen data

### 3. **Early Stopping**
   - Stops training when validation loss plateaus
   - Prevents overfitting and saves training time

### 4. **Learning Rate Reduction**
   - Reduces learning rate when validation loss plateaus
   - Enables finer optimization in later stages

### 5. **Data Normalization**
   - Pixel values normalized to [0, 1] range
   - Improves model training efficiency

## Results and Visualizations

After running the scripts, the following files are generated:

1. **training_history.png**: Training and validation accuracy/loss curves
2. **confusion_matrix.png**: Confusion matrix showing prediction patterns
3. **prediction_sample_*.png**: Individual prediction visualizations
4. **digit_recognition_final.h5**: Trained model for production use

## Troubleshooting

### Issue: Out of Memory Error
**Solution**: Reduce batch size in `train.py` (change batch_size from 128 to 64)

### Issue: Low Accuracy
**Solution**: Ensure data is properly normalized and model has been trained for enough epochs

### Issue: TensorFlow GPU Issues
**Solution**: Install CPU-only version or check CUDA/cuDNN compatibility

## Future Enhancements

- [ ] CNN-based architecture for improved accuracy
- [ ] Rest API for digit prediction
- [ ] Web interface for real-time digit drawing
- [ ] Data augmentation techniques
- [ ] Transfer learning experiments
- [ ] Model compression and optimization

## Author & Credits

**Project**: Handwritten Digit Recognition System
**Date**: March 2026
**Technologies**: TensorFlow, Keras, Python

Based on the MNIST dataset by Yann LeCun et al.

## License

This project is open source and available for educational purposes.

## References

- MNIST Dataset: http://yann.lecun.com/exdb/mnist/
- TensorFlow Documentation: https://www.tensorflow.org/
- Keras API: https://keras.io/

---

**Happy Learning! 🚀**
## Author

**Mayank Priyadarshi**
- 💻 GitHub: [mayankpriyadarshi25](https://github.com/mayankpriyadarshi25)
      Built during internship at **YBI Foundation** (Nov–Dec 2024).