# 🐕 Dog Breed Classification

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A comprehensive dog breed classification system built with PyTorch, featuring transfer learning from state-of-the-art pretrained models. This project classifies images into 143 different dog breeds with high accuracy, utilizing a diverse dataset and an intuitive GUI for easy inference.

![GUI Screenshot](images/app_test_prediction.png)

## 📋 Table of Contents

- [Features](#features)
- [Datasets](#datasets)
- [Model Architectures](#model-architectures)
- [Performance](#performance)
- [Installation](#installation)
- [Usage](#usage)
- [GUI Application](#gui-application)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## ✨ Features

- **Multiple Model Support**: Choose from ResNet101, VGG19, or GoogleNet for breed classification
- **High Accuracy**: Achieves up to 86.12% test accuracy with ResNet101
- **User-Friendly GUI**: Intuitive Tkinter-based interface for easy image classification
- **Transfer Learning**: Leverages pretrained ImageNet weights for robust feature extraction
- **Comprehensive Dataset**: 20,000+ images across 143 dog breeds
- **Detailed Evaluation**: Complete classification reports and performance metrics

## 📊 Datasets

The dataset combines four publicly available Kaggle datasets for enhanced diversity:

1. [**Stanford Dogs Dataset**](https://www.kaggle.com/datasets/jessicali9530/stanford-dogs-dataset): 120 dog breeds
2. [**Dog Breed Classification**](https://www.kaggle.com/datasets/abhinavkrjha/dog-breed-classification): Additional breed images
3. [**Dog Breed Image Dataset**](https://www.kaggle.com/datasets/khushikhushikhushi/dog-breed-image-dataset): Extended collection
4. [**70 Dog Breeds-Image Data Set**](https://www.kaggle.com/datasets/gpiosenka/70-dog-breedsimage-data-set): Curated 70-breed set

![DatasetSamples](images/sample_images.png)
**Dataset Statistics:**
- Total images: 20,000+
- Number of breeds: 143
- Split: 70% train, 15% validation, 15% test

**Preprocessing Steps:**
- Image validation and corruption filtering
- Breed name standardization
- Stratified train/validation/test split

## 🏗️ Model Architectures

Three advanced architectures with custom classification heads:

### ResNet101 Classifier
- **Base**: ResNet101 pretrained on ImageNet
- **Features**: 2048-dimensional feature vector
- **Classifier**: Linear(2048→512) → ReLU → Dropout(0.4) → Linear(512→143)
- **Input**: 224×224 RGB images

### VGG19 Classifier
- **Base**: VGG19 pretrained on ImageNet
- **Features**: 25088-dimensional flattened features
- **Classifier**: AdaptiveAvgPool → Flatten → Linear(25088→512) → ReLU → Dropout(0.4) → Linear(512→143)
- **Input**: 224×224 RGB images

### GoogleNet Classifier
- **Base**: GoogleNet (Inception v1) pretrained on ImageNet
- **Features**: 1024-dimensional inception features
- **Classifier**: AdaptiveAvgPool → Flatten → Linear(1024→512) → ReLU → Dropout(0.4) → Linear(512→143)
- **Input**: 224×224 RGB images

**Training Details:**
- Optimizer: Adam (lr=0.001)
- Loss: CrossEntropyLoss
- Epochs: 30
- Data Augmentation: Random horizontal flip, color jitter

## 📈 Performance

Comprehensive evaluation results on the test set:

| Model      | Test Accuracy | Macro F1-Score | Weighted F1-Score | Training Time |
|------------|---------------|----------------|-------------------|---------------|
| **ResNet101**  | **86.12%**   | **0.84**      | **0.86**         | ~4 hours     |
| VGG19      | 75.12%       | 0.72          | 0.75             | ~6 hours     |
| GoogleNet  | 77.59%       | 0.74          | 0.77             | ~5 hours     |

| ResNet Performance |
|------------|
![ResNet101 Performance](images/resnet_performance.png)

| VGG Performance |
|------------|
![VGG19 Performance](images/vgg_performance.png)

| GoogleNet Performance |
|------------|
![GoogleNet Performance](images/googlenet_performance.png)

*ResNet101 achieves the highest accuracy with efficient training. Detailed reports available in `classification_report_*.txt` files.*

## Test Images
| ResNet Test Images |
|------------|
![ResNet101 Test Image](images/resnet_test_image.png)

| VGG Test Images |
|------------|
![VGG19 Test Images](images/vgg_test_image.png)

| GoogleNet Test Images |
|------------|
![GoogleNet Test Images](images/googlenet_test_image.png)
## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- PyTorch 1.12+
- CUDA-compatible GPU (optional)

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/walid-moussa55/dog-breed-classification.git
   cd dog-breed-classification
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the trained models:
   - Create a `models` folder in the project root directory.
   - Download the model weights from [Kaggle: Dog Breed Classifier Models](https://www.kaggle.com/models/habbochabbo/dog_breed_classifier).
   - Place the downloaded weights (`breed_resnet.pth`, `breed_vgg.pth`, `breed_googlenet.pth`, and `dog_breed_dict.pkl`) into the `models` directory.

## 💻 Usage

### Command-Line Inference
Use the inference script for programmatic predictions:
```python
from run_ui import predict_breed

# Predict breed from image
breed = predict_breed('path/to/dog/image.jpg', model_name='resnet')
print(f"Predicted breed: {breed}")
```

### GUI Application
Launch the user-friendly interface:
```bash
python run_ui.py
```

Features:
- Real-time preview
- Model selection dropdown
- Progress indication during prediction

![GUI Interface](images/app_test_prediction.png)

## 📁 Project Structure

```
dog-breed-classification/
│
├── dog-breed-classification.ipynb    # Main training notebook
├── run_ui.py                         # GUI application
│
├── breed_resnet_classifier.py        # ResNet101 model class
├── breed_vgg_classifier.py           # VGG19 model class
├── breed_googlenet_classifier.py     # GoogleNet model class
│
├── breed_resnet.pth                  # ResNet101 weights
├── breed_vgg.pth                     # VGG19 weights
├── breed_googlenet.pth               # GoogleNet weights
├── dog_breed_dict.pkl                # Breed label mapping
│
├── classification_report_resnet.txt  # ResNet101 metrics
├── classification_report_vgg.txt     # VGG19 metrics
├── classification_report_googlenet.txt # GoogleNet metrics
│
├── resnet_performance.png            # Training plots
├── vgg_performance.png
├── googlenet_performance.png
│
├── resnet_test_image.png             # Model test samples
├── vgg_test_image.png
├── googlenet_test_image.png
|
├── app_test_prediction.png           # GUI test prediction screenshot
├── sample_images.png                 # Dataset sample images
│
├── requirements.txt                  # Python dependencies
│
└── README.md                         # This file
```

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project utilizes publicly available datasets. Refer to original Kaggle dataset licenses for usage terms.

## 🙏 Acknowledgments

- Stanford University for the Dogs Dataset
- Kaggle community for additional datasets
- PyTorch team for the excellent deep learning framework

## 👤 Author

**[WAM Development](https://github.com/walid-moussa55)**

## 📝 Summary

This Dog Breed Classification project demonstrates the power of transfer learning in computer vision. By leveraging pretrained models like ResNet101, VGG19, and GoogleNet, we've achieved high accuracy (up to 86.12%) in classifying 143 different dog breeds. The project includes a comprehensive dataset, detailed model architectures, performance analysis, and an intuitive GUI for easy inference. Whether you're a researcher exploring deep learning techniques or a developer building AI applications, this project provides a solid foundation for dog breed classification tasks.

---

*Built with ❤️ using PyTorch and transfer learning*
