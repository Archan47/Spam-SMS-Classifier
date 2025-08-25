import streamlit as st
import pickle
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = nltk.wordpunct_tokenize(text)
    alfanum = []
    for i in text:
        if i.isalnum():
            alfanum.append(i)

    text = alfanum[:]
    alfanum.clear()

    for i in text:
        if i  not in stopwords.words('english') and i not in string.punctuation:
            alfanum.append(i)

    text = alfanum[:]
    alfanum.clear()

    for i in text:
        alfanum.append(ps.stem(i))

    return " ".join(alfanum)


tfidf = pickle.load(open('vectorizer.pkl','r+b'))
model = pickle.load((open('model.pkl','r+b')))

st.title("SMS Spam Classifier")
input_sms = st.text_input("Enter the message")

if st.button("Predict"):

    transformed_sms = transform_text(input_sms)

    vector_input = tfidf.transform([transformed_sms])

    result = model.predict(vector_input)[0]

    if result == 1:
        st.header("SPAM")
    else:
        st.header("Not SPAM")


#streamlit run spam_classification_app.py