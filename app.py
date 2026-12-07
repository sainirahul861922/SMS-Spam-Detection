
import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

model = joblib.load(r"D:\SMS_Spam_Detection\spam_model.pkl")
tfidf = joblib.load(r"D:\SMS_Spam_Detection\tfidf_vectorizer.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

st.title("📩 SMS Spam Detection")
st.write("AI/ML Based Spam Message Detection System")

message = st.text_area("Enter Your SMS Message:")

if st.button("Check Message"):

    if message.strip() == "":
        st.warning("Please enter a message!")

    else:
        cleaned_message = clean_text(message)
        message_vector = tfidf.transform([cleaned_message])

        prediction = model.predict(message_vector)[0]

        if prediction == 1:
            st.error("🚨 SPAM MESSAGE DETECTED!")
        else:
            st.success("✅ HAM MESSAGE - Normal Message")
