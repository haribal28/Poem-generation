# 📝 Poem Generation using LSTM

## 📌 Project Overview

This project focuses on generating creative and meaningful poems using a deep learning model based on Long Short-Term Memory (LSTM). The model learns language patterns from a dataset and generates poem-like text based on user input.

---

## 🎯 Aim

To develop a deep learning model using LSTM that can automatically generate poems based on a given starting text.

---

## 🔴 Problem Statement

Generating poems requires creativity and understanding of language structure, which is difficult to automate using traditional methods. This project aims to build an intelligent system that can generate human-like poems using deep learning techniques.

---

## ⚙️ Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Requests
* NLP (Natural Language Processing)

---

## 📂 Dataset

The dataset is downloaded from GitHub (Tiny Shakespeare dataset), which contains rich text suitable for training text generation models.

---

## ⚙️ Algorithm

1. Import required libraries
2. Download dataset from GitHub
3. Preprocess text (lowercase, remove special characters)
4. Tokenize text into sequences
5. Create input-output pairs
6. Apply padding
7. Build LSTM model (Embedding + LSTM + Dense)
8. Train the model
9. Generate poem using user input

---

## 🚀 How to Run

1. Install dependencies:

   ```bash
   pip install tensorflow pandas
   ```

2. Run the Python file:

   ```bash
   python poem_generator.py
   ```

3. Enter starting text when prompted:

   ```
   Enter starting words: love is
   ```


## 📊 Result

The model successfully generates meaningful and creative poems based on input text. It learns word patterns and produces human-like poetic sequences.


## 🔥 Future Enhancements

* Use larger and dedicated poem datasets
* Implement Bidirectional LSTM
* Add web interface using Flask
* Improve creativity using temperature sampling



## 📌 Conclusion

This project demonstrates the ability of LSTM networks to generate human-like text and highlights the potential of deep learning in creative applications like poetry generation.
