# image classification using CNN
# 🧠 Image Classification using CNN

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)

> A robust Deep Learning framework utilizing Convolutional Neural Networks (CNN) to classify images from the Caltech-101 dataset with high precision.

---

## 📖 Overview

This repository hosts a complete end-to-end pipeline for **Image Classification**. It leverages a custom CNN architecture tailored for feature extraction and pattern recognition across diverse object categories. The system is designed to handle training on the **Caltech-101** dataset and performing inference on real-world test images.

### Key Features
* **Custom CNN Architecture:** Optimized for spatial hierarchy extraction.
* **Caltech-101 Integration:** Seamless data loading and preprocessing for the Caltech-101 dataset.
* **Real-time Inference:** dedicated pipeline to test on custom inputs (e.g., Pizza, Strawberry).
* **Visualization:** Automated generation of result plots and confidence scores.

---

## 📂 Project Structure

```bash
├── data/
│   └── caltech-101/       # Training dataset (e.g., yin_yang, accordion, etc.)
├── inputs/
│   └── test_images/       # Custom images for inference (pizza.jpg, strawberry.jpg)
├── outputs/               # Generated predictions and visualization plots
├── main.py                # Primary entry point for training and testing
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
