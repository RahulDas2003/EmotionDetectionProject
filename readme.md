# 🧠 Emotion Detection from Text

This project uses Machine Learning to detect **emotions from user text input**, such as happiness, sadness, anger, and more. It includes:
- A text classification model trained using **TF-IDF + SVM**
- A simple and interactive **Streamlit** app for live predictions

---

## 🚀 Features

- 📊 Trained on a labeled dataset of text-emotion pairs (`emotions.csv`)
- 🧠 Uses Scikit-learn pipeline with **TF-IDF Vectorizer + SVM Classifier**
- 💬 Detects emotions like: `joy`, `sad`, `love`, `anger`, `fear`, `surprise`
- 🎯 Simple Streamlit web interface for user input and prediction
- ✅ Accuracy up to **90%+** on well-preprocessed datasets

---

## 📁 Folder Structure

EmotionDetectionProject/
│
├── emotions.csv # Dataset (text, label)
├── train_model.py # Model training script (TF-IDF + SVM)
├── streamlit_app.py # Streamlit frontend for prediction
├── model/
│ ├── emotion_model.pkl # Trained ML pipeline (auto-created)
│ └── label_map.json # Optional: Map label indices to emotion names
└── README.md
 # Project info

 
---

## 📦 Requirements

Install required packages using:

```bash
pip install -r requirements.txt

Or manually:

pip install streamlit scikit-learn pandas joblib

🏋️‍♂️ How to Train the Model
Run the following script to train and save your model:

python train_model.py

This will:

Load the emotions.csv dataset

Train the SVM classifier

Save the model pipeline to model/emotion_model.pkl

💻 How to Run the Web App
After training:

streamlit run streamlit_app.py


