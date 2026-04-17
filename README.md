# 🧠 Brain Tumor MRI Classification

### CNN vs Vision Transformer (ViT) - A Comparative Deep Learning Study

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Project Overview

This project investigates how different deep learning architectures perform on **brain tumor MRI classification**, comparing:

*  A custom-built **Convolutional Neural Network (CNN)**
*  A pre-trained **Vision Transformer (ViT)** model (Hugging Face) with a custom-built classification head.

The goal is to evaluate:

* Performance differences (accuracy, generalization)
* Practical trade-offs (training time, complexity)
* Real-world usability across environments (Colab vs local)

---

## 🖼️ Example MRI Images

```id="v1l1u8"
![Sample MRI](assets/sample_images.png)
```

---

## 🧪 Problem Statement

Given an MRI scan, classify it into one of the following four categories:

* Glioma tumor
* Meningioma tumor
* Pituitary tumor
* No tumor

This is a **multi-class image classification problem** with real-world medical relevance.

---

## 📊 Dataset

* Source: Kaggle Brain Tumor MRI dataset
* ~7,200 images total
* Balanced across 4 classes

📌 Dataset is not included due to size restrictions. Follow these steps to download it:

## 📥 Dataset Download Instructions

This project uses the **Brain Tumor MRI Dataset** from Kaggle.

Since the dataset is not included in this repository, follow the steps below to download it.

---

### 🔹 Step 1: Create a Kaggle Account

Go to: https://www.kaggle.com
Sign up (if you don’t already have an account).

---

### 🔹 Step 2: Generate API Token

1. Click your profile icon → **Settings**
2. Scroll to **API**
3. Click **“Create New Token”**

This will download a file:

```id="h07h6v"
kaggle.json
```

---

### 🔹 Step 3: Place API Key

Move the file to:

```bash id="0e6h5l"
~/.kaggle/kaggle.json
```

Then set permissions:

```bash id="k1fd6z"
chmod 600 ~/.kaggle/kaggle.json
```

---

### 🔹 Step 4: Install Kaggle CLI

```bash id="m8r3lq"
pip install kaggle
```

---

### 🔹 Step 5: Download Dataset

Run:

```bash id="6kqg1g"
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset
```

---

### 🔹 Step 6: Extract Dataset

```bash id="5mqc7h"
unzip brain-tumor-mri-dataset.zip -d data/
```

---

### 📁 Expected Folder Structure

After extraction, you should have:

```id="0b8f8p"
data/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── pituitary/
    └── notumor/
```

---

### 🟡 Optional: Download via Browser

If you prefer not to use the CLI:

1. Visit: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
2. Click **Download**
3. Extract into:

```id="6xv1i2"
data/
```

---

### ⚠️ Notes

* Make sure your notebook points to the correct path:

```python id="k7a7mq"
DATA_ROOT = Path("data")
```

* On Google Colab, you will need to upload `kaggle.json` manually or mount Google Drive.

---

### 🚀 Colab Quick Setup (optional)

```python id="b3h9lq"
!pip install kaggle -q

from google.colab import files
files.upload()  # upload kaggle.json

!mkdir -p ~/.kaggle
!mv kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

!kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p data/ --unzip
```

Download and place it in:

```id="q3rxy8"
/data/
```

---

## ⚙️ Tech Stack

* **Deep Learning:** TensorFlow / Keras
* **Transformers:** Hugging Face Transformers
* **Data Handling:** NumPy, Pandas
* **Visualization:** Matplotlib
* **Training:** Local + Google Colab (GPU)

---

## 🧠 Models Implemented

### 🟢 CNN (Custom Architecture)

* Convolution + pooling blocks
* Global Average Pooling
* Dense classifier
* Data augmentation pipeline
* Efficient `tf.data` input pipeline

✔ Lightweight
✔ Fast training
✔ Strong baseline performance

---

### 🔵 Vision Transformer (ViT)

* Pretrained transformer backbone
* Fine-tuned on MRI dataset
* Patch-based image representation

✔ Captures global relationships
✔ Modern architecture
⚠ Higher computational cost

---

## 📈 Results

| Model | Accuracy | Notes                       |
| ----- | -------- | --------------------------- |
| CNN   | **~81%** | Fast, efficient             |
| ViT   | **~77%** | Better global understanding |

---

## 🏗️ Project Structure

```id="bn0p0u"
project/
│
├── 01_exploration.ipynb
├── 02_cnn_baseline.ipynb
├── 03_vit_transfer.ipynb
│
├── saved_weights/
│   ├── best_cnn.weights.h5
│   ├── best_phase2.weights.h5
│
├── data/
├── assets/
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 🔹 Local Setup

```bash id="g6v3ra"
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

### 🔹 Run exploration of the dataset

```id="gxy5im"
jupyter notebook 01_exploration.ipynb
```

### 🔹 Run CNN

```id="gxy5im"
jupyter notebook 02_cnn_baseline.ipynb
```

---

### 🔹 Run ViT

```bash id="rnhg7c"
pip install transformers==4.41.2 tf-keras
```

```id="kj0yhl"
jupyter notebook 03_vit_transfer.ipynb
```

---

### Google Colab
💡 This project can also be run on Google Colab to take advantage of free GPU acceleration.
Simply upload the notebook, install the required dependencies, and download the dataset using the provided Kaggle instructions.

---

## 💾 Model Loading (Recommended Approach)

Due to version compatibility issues, **weights-based loading is preferred**.

```python id="y62k2o"
def build_model():
    ...
    
model = build_model()
model.load_weights("weights/best_cnn.weights.h5")
```
### 
👉 Download all pretrained weights (CNN + ViT):  
[Google Drive Folder](https://drive.google.com/drive/folders/1FVfUxX1rowfxLiUjw5MG_VB8FCyDGCYo?usp=drive_link)

After downloading, place the files as follows:

project/
└── weights/
       └── best_cnn.weights.h5
       └── best_vit.weights.h5
       
🔄 Loading the CNN Model
model = build_cnn_model()
model.load_weights("weights/best_cnn.weights.h5")

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
🔄 Loading the ViT Model
from transformers import TFViTModel

model = TFViTModel.from_pretrained("google/vit-base-patch16-224")
model.load_weights("weights/best_phase2.weights.h5")

⚠️ Notes
These are weights only, not full serialized models
You must rebuild the model architecture before loading weights
Ensure TensorFlow and Transformers dependencies are installed correctly

---

## ⚠️ Key Engineering Challenges

### 1. TensorFlow ↔ Transformers Compatibility

* Keras 3 is not fully supported by Transformers
* Solution: install `tf-keras`

---

### 2. Model Portability

* `.keras` models failed across environments
* Solution:

  * Save **weights only**
  * Rebuild architecture when loading

---

### 3. Environment Divergence

* Local vs Colab dependency differences
* Managed via:

  * version pinning
  * reproducible setup

---

## 🧠 Key Learnings

* CNNs remain strong baselines for medical imaging
* Vision Transformers require careful setup but offer scalability
* **Environment management is critical in ML projects**
* Training a ViT from scratch produces poor results and model collapse: ViT need to be trained on a large dataset. Unfortunately, for medical images, that's rarely the case (patient consent, data protection). The dataset used in this project is insufficient to train a ViT from scratch.

---

## 🔮 Future Improvements

* Hyperparameter tuning
* Cross-validation
* Model ensembling (CNN + ViT)
* Deployment (FastAPI / Streamlit)

---

## 📸  Predictions / Confusion Matrix

```id="v1l1u8"
![Sample MRI](assets/cnn_confusion_matrix.png)
```
```id="v1l1u8"
![Sample MRI](assets/vit_transfer_confusion.png)
```
```id="v1l1u8"
![Sample MRI](assets/full_comparison.png)
```
---

## 📬 Contact

If you found this project interesting or have questions, feel free to reach out at [monica.nnn@gmail.com](mailto:monica.nnn@gmail.com)

---

## ⭐ If you like this project

Give it a star ⭐. It helps a lot!

