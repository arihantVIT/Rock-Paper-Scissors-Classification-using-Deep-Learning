# Rock Paper Scissors Hand Gesture Recognition

A deep learning project that recognizes hand gestures for Rock, Paper, and Scissors using a Convolutional Neural Network (CNN) trained on TensorFlow datasets. The model can perform real-time predictions from webcam input.

## Project Overview

This project consists of two main components:

1. **Model Training** (`train.ipynb`) - Trains a CNN model on the TensorFlow Rock Paper Scissors dataset
2. **Real-time Prediction** (`main.py`) - Uses the trained model to recognize gestures from webcam input

## Features

- **CNN-based Architecture** - 4 convolutional layers with pooling for efficient feature extraction
- **Data Augmentation** - Includes flip, color, rotation, zoom, and inversion augmentations
- **Real-time Inference** - Webcam-based live gesture recognition with confidence scores
- **TensorFlow Integration** - Uses TensorFlow/Keras for model training and inference

## Requirements

- Python 3.7+
- TensorFlow >= 2.13.0
- OpenCV >= 4.8.0
- NumPy >= 1.24.0
- Matplotlib >= 3.7.0
- TensorFlow Datasets >= 4.9.0
- AutoPy >= 4.0.0

## Installation

1. **Clone or download the project**

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - On Windows:
     ```bash
     venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training the Model

Run the Jupyter notebook to train the model:

```bash
jupyter notebook train.ipynb
```

The notebook will:
- Load the rock_paper_scissors dataset from TensorFlow Datasets
- Preprocess and augment the training data
- Build and compile the CNN model
- Train for 15 epochs
- Save the model as `rock_paper_scissors_model.keras`

### Real-time Prediction

Run the main script for webcam-based gesture recognition:

```bash
python main.py
```

**Controls**:
- Press `q` to quit the application

**How it works**:
- Opens your webcam
- Displays a 220×220 green rectangle indicating the gesture capture area
- Predicts the gesture (Rock, Paper, or Scissors) from the captured frame
- Shows the prediction and confidence score on the video stream

## Model Architecture

The CNN model consists of:

- **Input Layer**: 150×150×3 (RGB images)
- **Conv Block 1**: 64 filters, 3×3 kernel → MaxPooling 2×2
- **Conv Block 2**: 64 filters, 3×3 kernel → MaxPooling 2×2
- **Conv Block 3**: 128 filters, 3×3 kernel → MaxPooling 2×2
- **Conv Block 4**: 128 filters, 3×3 kernel → MaxPooling 2×2
- **Flatten Layer**
- **Dropout**: 50%
- **Dense Layer**: 512 units, ReLU activation
- **Output Layer**: 3 units (Rock, Paper, Scissors), Softmax activation

**Training Configuration**:
- Optimizer: RMSprop (learning rate: 0.001)
- Loss: Sparse Categorical Crossentropy
- Metrics: Accuracy
- Batch Size: 32

## Dataset

The project uses the TensorFlow Datasets `rock_paper_scissors` dataset:
- **Training samples**: ~2,892 images
- **Test samples**: ~29 images
- **Image size**: 300×300 (resized to 150×150 for training)
- **Classes**: 3 (Rock, Paper, Scissors)

## Data Augmentation

To improve model robustness, the following augmentations are applied:
- Random horizontal and vertical flips
- Random color adjustments (hue, saturation, brightness, contrast)
- Random 90° rotations
- Random zoom crops
- Random inversion

## Project Structure

```
Rock Paper Scissors/
├── main.py                              # Real-time prediction script
├── train.ipynb                          # Model training notebook
├── requirements.txt                     # Python dependencies
├── README.md                            # This file
├── rock_paper_scissors_model.keras      # Trained model
├── rock_paper_scissors_model_1.keras    # Alternative model
├── logs/                                # TensorBoard logs
├── tmp/                                 # Temporary files and checkpoints
└── venv/                                # Virtual environment
```

## Performance

The model achieves high accuracy on both training and test sets after training for 15 epochs with data augmentation.

## Notes

- Ensure good lighting when using the webcam for real-time prediction
- Keep your hand within the green rectangle for best results
- The confidence score indicates how certain the model is about its prediction

## Future Enhancements

- Add support for more gestures (e.g., Lizard, Spock)
- Implement hand tracking for gesture localization
- Optimize model for edge devices
- Add GUI interface for easier interaction
- Include model quantization for faster inference
