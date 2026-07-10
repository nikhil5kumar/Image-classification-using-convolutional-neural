# Image Classification Using Convolutional Neural Networks

This project builds, trains, and evaluates a Convolutional Neural Network (CNN) to classify images from the **CIFAR-10 dataset** into 10 distinct categories. 

The project supports training a model, saving it to disk, and loading the saved model to classify custom user-uploaded images without needing to retrain.

---

## 📊 Dataset: CIFAR-10
The CIFAR-10 dataset consists of **60,000** 32x32 color images in **10 classes** (6,000 images per class):
*   `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`
*   **Training Set**: 50,000 images
*   **Test Set**: 10,000 images

---

## 🛠️ Project Structure
```text
cifar10-image-classification/
│
├── README.md                 # Project documentation and guide
├── requirements.txt          # Python dependencies
├── cifar10_cnn_model.keras   # Saved trained model file
├── test_car.png              # Test image for custom predictions
├── .gitignore                # Protects git from uploading local caches
│
├── src/                      # Source code
│   ├── data_loader.py        # Dataset loading and preprocessing
│   ├── model.py              # CNN model architecture definition
│   ├── train.py              # Model training, evaluation, and saving
│   └── predict.py            # Custom image prediction script
│
└── notebooks/                # Jupyter notebooks
    └── cifar10_image_classification.ipynb
```

---

## 🧠 CNN Model Architecture
Our network is built using the TensorFlow/Keras Sequential API:
1.  **Conv2D Layer** (32 filters, 3x3 kernel, ReLU activation) + **MaxPooling2D** + **Dropout** (25%)
2.  **Conv2D Layer** (64 filters, 3x3 kernel, ReLU activation) + **MaxPooling2D** + **Dropout** (25%)
3.  **Conv2D Layer** (64 filters, 3x3 kernel, ReLU activation)
4.  **Flatten Layer**
5.  **Dense Layer** (64 units, ReLU activation) + **Dropout** (50%)
6.  **Output Dense Layer** (10 logits)

---

## 🚀 Setup and Installation

### 1. Set up a Virtual Environment
```bash
python -m venv .venv
# Activate on Windows:
.venv\Scripts\activate
# Activate on macOS/Linux:
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 How to Run

### Method 1: Using Jupyter Notebook
Open and run [cifar10_image_classification.ipynb](notebooks/cifar10_image_classification.ipynb) in **VS Code** or **Google Colab** to train the model, visualize the training curves, and test image predictions step-by-step.

### Method 2: Running Standalone Python Scripts
1.  **Train and Evaluate**:
    ```bash
    cd src
    python train.py
    ```
    This downloads the dataset, trains the model for 10 epochs, evaluates the test set, saves the model as `cifar10_cnn_model.keras`, and outputs `training_curves.png`.

2.  **Predict Custom Images (Without Retraining)**:
    ```bash
    cd src
    python predict.py
    ```
    Enter the path to your image (e.g. `../test_car.png`) to load the saved model and display the predicted class and confidence.
