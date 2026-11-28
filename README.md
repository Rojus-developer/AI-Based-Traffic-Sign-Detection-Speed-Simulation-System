# 🚦 AI-Based Traffic Sign Detection and Classification System

## 📌 Project Overview

The **AI-Based Traffic Sign Detection and Classification System** is a deep learning and computer vision project designed to recognize and classify traffic signs automatically.

The project uses the **GTSRB (German Traffic Sign Recognition Benchmark) dataset** and a transfer learning approach with **MobileNetV2** to classify traffic signs into 43 different categories.

The objective is to support intelligent transportation systems and contribute to road safety through automated traffic sign recognition.

## 🎯 Project Objectives

- Develop a deep learning model for traffic sign classification.
- Recognize 43 different traffic sign categories.
- Apply image preprocessing techniques to improve model performance.
- Use transfer learning with MobileNetV2.
- Explore real-time traffic sign recognition using computer vision.
- Provide a foundation for intelligent transportation and driver assistance systems.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing and computer vision |
| TensorFlow | Deep learning framework |
| Keras | Model development and training |
| MobileNetV2 | Traffic sign classification |
| NumPy | Numerical operations and image arrays |
| Matplotlib | Training performance visualization |
| GTSRB | Traffic sign dataset |
| VS Code | Development environment |

## 🏗️ System Architecture

The classification pipeline follows these steps:

```text
       Input Traffic Sign Image
                 |
                 v
        Image Preprocessing
                 |
                 v
          MobileNetV2
        Deep Learning Model
                 |
                 v
       Feature Extraction
                 |
                 v
       Traffic Sign Classification
                 |
                 v
          Predicted Class
                 |
                 v
          Display Result
```

### Architecture Components

**1. Input Acquisition**

Traffic sign images are provided to the system as input.

**2. Image Preprocessing**

Images are resized to 224 × 224 pixels and normalized to prepare them for the deep learning model.

**3. Model Development**

MobileNetV2 with ImageNet pretrained weights is used through transfer learning. A custom classification layer is added to recognize 43 traffic sign categories.

**4. Classification**

The trained model predicts the traffic sign category using a Softmax output layer.

**5. Result Visualization**

The classification results and training performance graphs can be viewed.

## 📂 Dataset

This project uses the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset.

- Dataset: GTSRB
- Number of classes: 43
- Training images: 31,368
- Validation images: 7,841
- Total images used: 39,209

Dataset folder structure:

```text
dataset/
│
├── train/
│   ├── 0/
│   ├── 1/
│   ├── 2/
│   ├── ...
│   └── 42/
│
└── val/
    ├── 0/
    ├── 1/
    ├── 2/
    ├── ...
    └── 42/
```

Each numbered folder represents a traffic sign category.

## ⚙️ Model Details

**Model:** MobileNetV2

**Approach:** Transfer Learning

**Input Image Size:** 224 × 224 × 3

**Output Classes:** 43

**Optimizer:** Adam

**Loss Function:** Categorical Crossentropy

**Activation Function:** Softmax

**Batch Size:** 32

**Training Epochs:** 20

## 📊 Model Performance

The MobileNetV2 model achieved the following validation result:

| Metric | Result |
|---|---:|
| Validation Accuracy | 78.6% |
| Training Epochs | 20 |
| Number of Classes | 43 |

The model performance was monitored using training and validation accuracy and loss graphs.

> Note: The reported accuracy is validation accuracy, not independent test-set accuracy.

## 📈 Training Visualization

Training accuracy and loss graphs are generated during model training.

You can add your training graph here:

```markdown
![Training Performance](models/training_plots.png)
```

## 💻 Installation and Setup

### Prerequisites

- Python 3.x
- VS Code
- Git
- Basic knowledge of Python

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

```bash
cd TrafficSignProject
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

### Step 3: Activate the virtual environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install tensorflow opencv-python numpy matplotlib
```

### Step 5: Prepare the dataset

Download the GTSRB dataset and organize the images into the following directories:

```text
dataset/train/
dataset/val/
```

Ensure that the 43 class folders are correctly organized.

### Step 6: Train the model

```bash
python train.py
```

After training, the model files and training visualization will be saved inside the `models/` directory.

## ▶️ Running the Project

After training, use the saved model in your prediction or inference script.

For example:

```python
from tensorflow.keras.models import load_model

model = load_model("models/best_model.h5")

print("Traffic sign classification model loaded successfully!")
```

You do not need to train the model again every time you run inference, provided the trained model file is available.

## 📁 Project Structure

```text
TrafficSignProject/
│
├── dataset/
│   ├── train/
│   └── val/
│
├── models/
│   ├── best_model.h5
│   ├── final_model.h5
│   └── training_plots.png
│
├── train.py
├── split_dataset.py
├── real_time_detection.py
├── requirements.txt
└── README.md
```

*The folder structure above is a suggested representation. Keep only the files and folders that actually exist in your repository.*

## 🚀 Future Enhancements

- Integrate YOLOv8 for traffic sign object detection.
- Implement bounding-box identification for traffic signs.
- Integrate MobileNetV2 with YOLOv8 for detection and classification.
- Improve classification accuracy through hyperparameter tuning and data augmentation.
- Optimize the system for real-time video processing.
- Explore NVIDIA CUDA GPU acceleration.
- Extend the system towards intelligent driver assistance applications.

## 👨‍💻 Author

**Your Name**

Final Year Project – AI-Based Traffic Sign Detection and Classification System

## 📜 License

This project is intended for educational and academic purposes.
