import streamlit as st
import joblib

# --- Load model ---
model_path = "model/emotion_model.pkl"
model = joblib.load(model_path)

# --- Emotion label map (edit this to match your dataset if needed) ---
label_map = {
    0: 'sad',
    1: 'joy',
    2: 'love',
    3: 'anger',
    4: 'fear',
    5: 'surprise'
}

emoji_map = {
    'sad': '😢',
    'joy': '😊',
    'love': '❤️',
    'anger': '😠',
    'fear': '😨',
    'surprise': '😲'
}

# --- Streamlit UI ---
st.set_page_config(page_title="Emotion Detector", page_icon="🧠", layout="centered")
st.title("🧠 Emotion Detection from Text (SVM + TF-IDF)")
st.write("Enter a message below and the model will predict the emotion.")

# --- Input box ---
user_input = st.text_area("Enter text here:", height=150)

# --- Predict ---
if st.button("Detect Emotion"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text.")
    else:
        prediction = model.predict([user_input])[0]
        emotion_label = label_map.get(prediction, "Unknown")
        emoji = emoji_map.get(emotion_label, "❓")
        st.success(f"**Predicted Emotion:** {emotion_label.capitalize()} {emoji}")
