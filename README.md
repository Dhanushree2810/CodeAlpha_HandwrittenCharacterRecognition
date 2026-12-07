
# Handwritten Character Recognition


## Live Demo

🚀 Try the application here:

https://codealphahandwrittencharacterrecognition-wsnsuusa9kgfatzwhqwgk.streamlit.app/


## Project Overview
This project is a Handwritten Character Recognition System developed using Deep Learning and Convolutional Neural Networks (CNN).

It can recognize handwritten digits (0–9) and English alphabets (A–Z) from uploaded images.

## Features
- Handwritten digit recognition (0–9)
- Handwritten alphabet recognition (A–Z)
- Image upload (PNG, JPG, JPEG)
- CNN-based prediction
- Confidence score display
- Interactive web interface using Streamlit

## Technologies Used
- Python
- TensorFlow and Keras
- CNN (Convolutional Neural Network)
- NumPy
- Pillow (PIL)
- Streamlit
- MNIST Dataset
- EMNIST Letters Dataset

## Project Structure
```text
CodeAlpha_HandwrittenCharacterRecognition/
│
├── app.py
├── train_model.py
├── train_alphabet.py
├── handwritten_digit_model.keras
├── handwritten_alphabet_model.keras
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder
```bash
cd CodeAlpha_HandwrittenCharacterRecognition
```

### 3. Create a virtual environment
```bash
py -3.12 -m venv .venv312
```

### 4. Activate the environment (Windows PowerShell)
```powershell
.\.venv312\Scripts\Activate.ps1
```

### 5. Install dependencies
```bash
pip install -r requirements.txt
```

### 6. Run the application
```bash
streamlit run app.py
```

## Datasets
- MNIST: Handwritten digit dataset.
- EMNIST Letters: Handwritten English alphabet dataset.

## Model
Two separate CNN models are trained:
- Digit recognition model
- Alphabet recognition model


## Future Enhancements
- Recognition of complete handwritten words and sentences.
- Integration of CRNN (Convolutional Recurrent Neural Network) for sequence-based recognition.
- Improved prediction accuracy with more diverse handwriting samples.


## Author
**Dhanushree Arangaswamy**
