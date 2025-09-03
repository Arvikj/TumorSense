# TumorSense: Brain Tumor Detection and Segmentation System

TumorSense is a comprehensive medical imaging application that combines deep learning classification and segmentation techniques to detect and analyze brain tumors from MRI scans. This project was developed for the IEEE Intellify 1.0 hackathon and was selected amongst the final teams for its innovative approach to medical AI diagnostics.

The system provides both tumor classification and precise segmentation with dimensional analysis, making it suitable for medical diagnostic assistance. It integrates two distinct deep learning frameworks to deliver accurate tumor detection, classification, and detailed morphological analysis.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Technical Architecture](#technical-architecture)
- [Dataset](#dataset)
- [Model Performance](#model-performance)
- [Directory Structure](#directory-structure)
- [Installation](#installation)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Technology Stack](#technology-stack)
- [Model Details](#model-details)
- [Web Interface](#web-interface)
- [File Structure Explained](#file-structure-explained)
- [Contributing](#contributing)
- [License](#license)

## Overview

TumorSense implements a dual-model approach for brain tumor analysis:

1. **Classification Stage**: A TensorFlow/Keras CNN model classifies MRI images into four categories: Glioma, Meningioma, Pituitary tumor, or No tumor
2. **Segmentation Stage**: A custom PyTorch U-Net model creates precise pixel-level tumor masks and calculates tumor dimensions

The system provides a web-based interface for easy interaction and displays comprehensive results including tumor type, medical information, segmentation masks, and quantitative measurements.

## Features

### Core Functionality
- **Multi-class Brain Tumor Classification**: Identifies Glioma, Meningioma, Pituitary tumors, or confirms absence of tumors
- **Precise Tumor Segmentation**: Creates pixel-accurate tumor boundary masks
- **Quantitative Analysis**: Calculates tumor area, width, and height in millimeters
- **Medical Information**: Provides detailed symptoms and characteristics for each tumor type
- **Visual Overlays**: Generates highlighted tumor regions on original images
- **Web Interface**: User-friendly upload and results display system

### Technical Features
- **Dual Framework Integration**: Seamlessly combines TensorFlow and PyTorch models
- **Real-time Processing**: Fast inference suitable for clinical workflows
- **Image Preprocessing**: Automatic normalization and resizing for optimal model performance
- **Batch Processing**: Support for multiple image analysis
- **REST API**: Programmatic access to classification functionality

## Technical Architecture

The system follows a microservices architecture with two main components:

### Web Application Server (deploy.py - Port 3000)
- Handles user interface and file uploads
- Manages session data and routing
- Integrates classification and segmentation pipelines
- Serves results with medical information

### Classification API Server (app.py - Port 5000)
- Provides REST API for tumor classification
- Loads and serves TensorFlow model predictions
- Handles image preprocessing and postprocessing
- Returns JSON responses with classification results

### Segmentation Pipeline (api.py)
- Executes when tumors are detected
- Loads PyTorch U-Net model
- Performs tumor boundary segmentation
- Calculates dimensional measurements
- Generates visualization overlays

## Dataset

The models are trained on the brain tumor dataset provided by Jun Cheng, containing 3,064 T1-weighted contrast-enhanced MRI images. The dataset includes three types of brain tumors with corresponding segmentation masks.

Dataset details:
- **Source**: https://figshare.com/articles/brain_tumor_dataset/1512427
- **Version**: 5
- **Image Dimensions**: 512 x 512 pixels
- **Format**: Grayscale (single channel)
- **Classes**: Glioma, Meningioma, Pituitary, No tumor

## Model Performance

### Classification Model
- **Accuracy**: 98%
- **Framework**: TensorFlow/Keras
- **Architecture**: Custom CNN
- **Input Size**: 256 x 256 RGB images
- **Output**: 4-class probability distribution

### Segmentation Model
- **Dice Score**: 0.77
- **Framework**: PyTorch
- **Architecture**: U-Net with filter configuration [16, 32, 64, 128, 256]
- **Input Size**: 512 x 512 grayscale images
- **Loss Function**: Combined BCE-Dice Loss
- **Training Duration**: 6 hours 45 minutes on GTX 1050Ti

## Directory Structure

```
├── api.py                              # Segmentation API and image processing pipeline
├── app.py                              # Classification API server (TensorFlow)
├── deploy.py                           # Main web application server
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── Tumor_Segmentation.ipynb            # Jupyter notebook which was used for segmentation model development
├── 
├── models/
│   └── TumorDetection.h5              # Trained TensorFlow classification model
├── 
├── saved_models/
│   ├── UNet-[16, 32, 64, 128, 256].pt     # Primary segmentation model
│   ├── UNet-[32, 64, 128, 256, 512].pt    # Alternative filter configuration
│   ├── UNet_tuning-[16, 32, 64, 128, 256, 512].pt  # Fine-tuned version
│   └── UNet_tuning-[8, 16, 32, 64, 128, 256, 512].pt  # Extended filter version
├── 
├── best_models/
│   └── UNet-[16, 32, 64, 128, 256].pt     # Best performing segmentation model
├── 
├── bts/                               # Brain Tumor Segmentation module
│   ├── __init__.py                   # Package initialization
│   ├── model.py                      # Dynamic U-Net architecture implementation
│   ├── classifier.py                 # Training, evaluation, and inference utilities
│   ├── loss.py                       # Custom loss functions (Dice, BCE-Dice)
│   ├── dataset.py                    # Data loading, augmentation, and preprocessing
│   └── plot.py                       # Visualization and plotting utilities
├── 
├── templates/                         # Flask HTML templates
│   ├── home.html                     # Main upload interface
│   └── result.html                   # Results display page
├── 
├── static/                            # Static web assets
│   ├── main.css                      # Custom CSS styling
│   ├── logo-black.svg                # Navigation bar logo
│   ├── logo-color.svg                # Favicon and colored branding
│   ├── logo-no-background.png        # PNG version of logo
│   ├── images/                       # User upload directory
│   └── output/                       # Generated results directory
│       ├── result.jpg                # Tumor overlay visualization
│       ├── result_box.jpg            # Dimensional analysis image
│       └── result_area.txt           # Tumor area measurement data
├── 
├── test_images/                       # Sample MRI images for testing
│   ├── test1.jpg                     # Glioma sample
│   ├── test2.jpg                     # Meningioma sample
│   ├── test3.jpg                     # Pituitary sample
│   ├── test4.jpg                     # No tumor sample
│   ├── test5.jpg                     # Additional test case
│   ├── test6.jpg                     # Additional test case
│   ├── test7.jpg                     # Additional test case
│   ├── test8.jpg                     # Additional test case
│   ├── test9.jpg                     # Additional test case
│   ├── test10.jpg                    # Additional test case
│   ├── test11.jpg                    # Additional test case
│   ├── test12.jpg                    # Additional test case
│   └── 1.jpg                         # Primary test image
├── 
├── Classification/                    # Tumor classification development
│   └── Classification_training.ipynb  # Jupyter notebook for classification model training
├── 
└── Mask_example/                      # Example segmentation results
    ├── 2698.jpg                      # Original MRI image
    ├── 2698_predicted.jpg            # Generated segmentation mask
    └── result.jpg                    # Final overlay result
```

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-compatible GPU (For faster inference)

### Setup Instructions

1. **Install dependencies**
```bash
pip install -r requirements.txt
```

2. **Verify installation**
```bash
python -c "import tensorflow as tf; import torch; print('Installation successful')"
```

### System Requirements
- **Memory**: Minimum 8GB RAM (16GB recommended)
- **Storage**: At least 2GB free space for models and dependencies
- **GPU**: Optional NVIDIA GPU with CUDA support for faster processing

## Usage

### Starting the Application

TumorSense requires two servers to run simultaneously:

**Terminal 1 - Classification API Server**
```bash
python app.py
```
This starts the classification API on `http://127.0.0.1:5000`

**Terminal 2 - Web Application**
```bash
python deploy.py
```
This starts the main web interface on `http://127.0.0.1:3000`

### Web Interface Usage

1. **Access the application**: Open `http://127.0.0.1:3000` in your web browser
2. **Upload image**: Click "Enter your image here" and select a brain MRI scan
3. **Submit**: Click the submit button to begin analysis
4. **View results**: The system will display:
   - Tumor classification result
   - Medical information about the detected tumor type
   - Segmentation overlay (if tumor detected)
   - Dimensional measurements and recommendations

### Supported Image Formats
- JPEG (.jpg, .jpeg)
- PNG (.png)
- Recommended resolution: 256x256 or 512x512 pixels

## API Reference

### Classification Endpoint

**POST** `/predict`

Classifies uploaded brain MRI images.

**Request Format:**
```bash
curl -X POST -F "file=@image.jpg" http://127.0.0.1:5000/predict
```

**Response Format:**
```json
{
    "class_id": "1",
    "class_name": "Glioma"
}
```

**Response Classes:**
- `"0"`: Glioma
- `"1"`: Meningioma  
- `"2"`: None (No tumor)
- `"3"`: Pituitary

### Segmentation API

The segmentation functionality is integrated into the web application workflow and is automatically triggered when a tumor is detected during classification.

## Technology Stack

### Backend Frameworks
- **Flask**: Web application framework
- **TensorFlow 2.10**: Classification model training and inference
- **PyTorch 1.13**: Segmentation model and custom architectures
- **OpenCV**: Image processing and visualization
- **NumPy**: Numerical computations
- **Pillow**: Image manipulation

### Frontend Technologies
- **HTML5**: Structure and markup
- **Bootstrap 4.5.2**: Responsive design and styling
- **CSS3**: Custom styling and layouts
- **JavaScript**: Interactive elements and form handling

### Development Tools
- **Python 3.8+**: Primary programming language
- **Werkzeug**: WSGI utilities
- **Requests**: HTTP client library

## Model Details

### Classification Model Architecture

The classification model uses a custom Convolutional Neural Network designed for medical image analysis:

**Input Processing:**
- Resize to 256x256 pixels
- RGB color normalization (pixel values scaled to 0-1)
- Batch dimension expansion for inference

**Model Characteristics:**
- Trained on a subset of the mentioned brain tumor dataset
- Optimized for medical imaging contrast patterns
- Four-class output with softmax activation
- Model file: `TumorDetection.h5`

### Segmentation Model Architecture

The segmentation model implements a Dynamic U-Net architecture with customizable filter configurations:

**Network Structure:**
```python
Encoder Path:
├── Conv Block 1: 16 filters
├── Conv Block 2: 32 filters  
├── Conv Block 3: 64 filters
├── Conv Block 4: 128 filters
└── Bottleneck: 256 filters

Decoder Path:
├── Upconv Block 4: 128 filters
├── Upconv Block 3: 64 filters
├── Upconv Block 2: 32 filters
└── Upconv Block 1: 16 filters
```

**Training Configuration:**
- **Optimizer**: Adam with learning rate scheduling
- **Initial Learning Rate**: 1e-3
- **Final Learning Rate**: 2.7249e-4
- **Scheduler**: ReduceLROnPlateau (factor=0.85, patience=2)
- **Epochs**: 100
- **Batch Size**: Configurable
- **Loss Function**: Combined BCE-Dice Loss

### Data Augmentation Strategy

The segmentation model training incorporates several augmentation techniques:

- **Horizontal Flipping**: 50% probability
- **Vertical Flipping**: 50% probability  
- **Random Rotation**: 15-75 degrees, 50% probability
- **Preprocessing**: Grayscale conversion and 512x512 resizing

## Web Interface

### Home Page Features
- Clean, medical-grade interface design
- TumorSense branding and navigation
- Secure file upload with validation
- Support for common image formats
- Responsive design for various devices

### Results Page Features
- **Classification Results**: Clear tumor type identification
- **Medical Information**: Expandable symptom descriptions
- **Segmentation Visualization**: Original image with tumor overlay
- **Dimensional Analysis**: Precise measurements in millimeters
- **Medical Recommendations**: Guidance based on tumor size
- **Navigation Controls**: Easy return to home page

### Medical Information Database

The system provides comprehensive medical information for each tumor type:

**Glioma Symptoms:**
- Headaches (especially morning headaches)
- Nausea and vomiting
- Confusion or cognitive decline
- Memory loss
- Personality changes or irritability
- Vision problems
- Speech difficulties
- Seizures

**Meningioma Symptoms:**
- Vision changes (double vision, blurriness)
- Gradual onset headaches
- Hearing loss or tinnitus
- Memory loss
- Loss of smell
- Seizures
- Weakness in arms or legs
- Language difficulties

**Pituitary Tumor Symptoms:**
- Headaches
- Vision problems (peripheral vision loss, double vision)
- Facial pain
- Drooping eyelid
- Seizures
- Nausea and vomiting

## File Structure Explained

### Core Application Files

**api.py**: The comprehensive segmentation pipeline module containing the `Api` class responsible for PyTorch U-Net model loading, advanced image preprocessing for segmentation tasks, tumor boundary mask generation, precise dimensional calculations, morphological analysis, and multi-layered visualization overlay creation with medical-grade accuracy measurements.

**app.py**: The primary classification API server that loads and serves the pre-trained TensorFlow model, provides RESTful `/predict` endpoint for tumor classification, handles sophisticated image preprocessing including normalization and resizing, and returns structured JSON responses containing tumor type predictions with confidence scores.

**deploy.py**: The main Flask web application server that orchestrates the complete user experience, manages secure file uploads with validation, handles complex routing between classification and segmentation workflows, maintains persistent user sessions, integrates both AI pipelines seamlessly, and serves comprehensive results with medical context.


### Development and Research Files

**Tumor_Segmentation.ipynb**: Comprehensive Jupyter notebook documenting the complete segmentation model development process, including data exploration, preprocessing pipeline development, U-Net architecture experimentation, training loop implementation, hyperparameter tuning, performance evaluation, and detailed analysis of segmentation results with visualizations.

**Classification/Classification_training.ipynb**: Detailed Jupyter notebook covering the classification model development workflow, featuring dataset analysis, data augmentation strategies, CNN architecture design, training methodology, performance metrics evaluation, confusion matrix analysis, and comparative studies of different classification approaches.

### Model Architecture Files

**models/TumorDetection.h5**: The production-ready TensorFlow/Keras classification model saved in HDF5 format, containing the complete neural network architecture optimized for brain tumor classification, pre-trained weights fine-tuned on medical imaging data, model compilation configuration with appropriate loss functions and optimizers, and embedded preprocessing parameters.

**saved_models/**: Directory containing trained PyTorch segmentation models, use the segmentation notebook for training/ testing models from within this directory (Currently only consists of the best trained model):
- **UNet-[16, 32, 64, 128, 256].pt**: Primary segmentation model with standard filter progression
- **UNet-[32, 64, 128, 256, 512].pt**: High-capacity model with increased filter sizes
- **UNet_tuning-[16, 32, 64, 128, 256, 512].pt**: Fine-tuned version with extended architecture
- **UNet_tuning-[8, 16, 32, 64, 128, 256, 512].pt**: Comprehensive model with full filter range

**best_models/UNet-[16, 32, 64, 128, 256].pt**: The highest-performing segmentation model selected through extensive validation testing, representing the optimal balance between accuracy, speed, and memory efficiency for production deployment.

### Brain Tumor Segmentation (BTS) Module

**bts/model.py**: Contains the `DynamicUNet` class implementing a flexible U-Net architecture with configurable filter sizes, customizable encoder-decoder structure, skip connections for feature preservation, and modular components allowing for easy architectural modifications and experimentation. (For customizing model filters and experimenting, it is recommended to add/remove encoder decoder blocks and change filter list length)

**bts/classifier.py**: Provides the comprehensive `BrainTumorClassifier` class encompassing complete model lifecycle management including training loop implementation, validation procedures, checkpoint saving and loading, TensorBoard integration for monitoring, learning rate scheduling, and inference utilities with batch processing capabilities.

**bts/loss.py**: Implements sophisticated loss functions specifically designed for medical image segmentation, including `DiceLoss` for measuring segmentation similarity, `BCEDiceLoss` combining binary cross-entropy with Dice coefficient for optimal training convergence, and additional metrics for comprehensive model evaluation.

**bts/dataset.py**: Contains the `TumorDataset` class providing comprehensive data handling capabilities including efficient data loading from various sources, sophisticated augmentation techniques (rotation, flipping, scaling), preprocessing pipelines for both training and inference, and batch preparation with proper memory management.

**bts/plot.py**: Visualization utilities for medical imaging including segmentation result plotting, training curve visualization, loss function graphs, comparison plots for model evaluation, and specialized medical imaging display functions with proper intensity scaling.

### Web Interface Components

**templates/home.html**: The primary web interface template featuring medical-grade design principles, Bootstrap-based responsive layout, secure file upload forms with client-side validation, intuitive navigation elements, accessibility compliance, and professional medical application styling.

**templates/result.html**: Comprehensive results display template showcasing classification outcomes with confidence indicators, detailed medical information with expandable sections, high-quality segmentation visualizations, precise dimensional measurements, clinical recommendations based on findings, and intuitive navigation controls.

### Static Web Assets

**static/main.css**: Custom CSS stylesheet defining the medical application theme, professional color schemes, responsive layout adjustments, typography optimized for medical interfaces, component-specific styling, and visual enhancements that maintain clinical professionalism while ensuring user-friendly interaction.

**static/logo-black.svg**: Professional TumorSense navigation logo in scalable vector format, designed for header navbar display with medical imaging aesthetics, optimized for various display resolutions and maintaining brand consistency across the application.

**static/logo-color.svg**: Full-color TumorSense branding logo used for favicons, application branding, and promotional materials, featuring medical imaging color schemes and professional design elements appropriate for healthcare applications.

**static/logo-no-background.png**: Transparent background PNG version of the logo for versatile usage in different contexts, presentations, and integration with various background colors while maintaining visual clarity.

**static/images/**: Secure upload directory where user-submitted MRI images are temporarily stored during processing, with appropriate file permissions, automatic cleanup procedures, and security measures to prevent unauthorized access.

**static/output/**: Results directory containing all generated visualizations and analysis outputs including segmentation overlays, dimensional analysis images, measurement data files, and processed results ready for display and download.

### Testing and Examples

**test_images/**: Comprehensive collection of sample MRI images covering all tumor types and edge cases, including high-quality Glioma examples, Meningioma samples, Pituitary tumor cases, normal brain images without tumors, various image qualities and resolutions, and challenging cases for system validation.

**Mask_example/**: Reference examples demonstrating segmentation capabilities with original MRI images, corresponding generated masks, and final overlay results, serving as visual documentation of system performance and expected output quality for different tumor types and image conditions.

## Contributing

Contributions to TumorSense are welcome and appreciated. Please follow these guidelines:

### Development Setup
1. Fork the repository
2. Create a feature branch (`git checkout -b feature-name`)
3. Make your changes with appropriate tests
4. Ensure all existing tests pass
5. Submit a pull request with detailed description

### Code Style
- Follow PEP 8 for Python code formatting
- Include docstrings for new functions and classes
- Add comments for complex logic sections
- Maintain consistent naming conventions

### Testing
- Test web interface functionality across different browsers
- Verify model predictions on sample images
- Check API endpoints with various input formats
- Ensure proper error handling and validation

