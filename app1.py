# import streamlit as st
# import numpy as np
# import re
# import pickle
# from tensorflow.keras.preprocessing.sequence import pad_sequences
# import nltk
# from nltk.corpus import stopwords
# from nltk.stem import WordNetLemmatizer

# import keras
# from keras.models import load_model
# from keras.layers import Embedding, LSTM, Dense

# # --- FIX FOR KERAS 3 ---
# class CompatibleEmbedding(Embedding):
#     def __init__(self, *args, **kwargs):
#         kwargs.pop('quantization_config', None)
#         super().__init__(*args, **kwargs)

# class CompatibleLSTM(LSTM):
#     def __init__(self, *args, **kwargs):
#         kwargs.pop('quantization_config', None)
#         super().__init__(*args, **kwargs)

# class CompatibleDense(Dense):
#     def __init__(self, *args, **kwargs):
#         kwargs.pop('quantization_config', None)
#         super().__init__(*args, **kwargs)

# # --- LOAD MODEL ---
# @st.cache_resource
# def load_my_model():
#     return load_model("lstm_model.h5", custom_objects={
#         'Embedding': CompatibleEmbedding,
#         'LSTM': CompatibleLSTM,
#         'Dense': CompatibleDense
#     })

# model = load_my_model()

# with open("tokenizer.pkl", "rb") as f:
#     tokenizer = pickle.load(f)

# max_review_length = 200

# # --- NLP SETUP ---
# nltk.download('stopwords')
# nltk.download('wordnet')
# nltk.download('omw-1.4')

# stop = stopwords.words('english')
# lemmatizer = WordNetLemmatizer()

# # ----------- PREPROCESS FUNCTION ----------- #
# def preprocess_text(text):
#     text = text.lower()

#     # remove digits
#     text = re.sub(r"\S*\d\S*", "", text)

#     # decontract
#     text = re.sub(r"won\'t", "will not", text)
#     text = re.sub(r"can\'t", "can not", text)
#     text = re.sub(r"n\'t", " not", text)

#     # remove special characters
#     text = re.sub(r"[^a-zA-Z\s]", "", text)

#     # remove stopwords
#     text = ' '.join([word for word in text.split() if word not in stop])

#     # lemmatization
#     tokens = [lemmatizer.lemmatize(w) for w in text.split()]

#     return " ".join(tokens)

# # ----------- PREDICTION FUNCTION ----------- #
# def predict_review(review):
#     review = preprocess_text(review)

#     seq = tokenizer.texts_to_sequences([review])
#     padded = pad_sequences(seq, maxlen=max_review_length)

#     pred = model.predict(padded, verbose=0)

#     label = np.argmax(pred)
#     confidence = round(float(np.max(pred)), 2)   # ✅ clean confidence

#     if label == 2:
#         sentiment = "Positive 😊"
#         css_class = "positive"
#     elif label == 1:
#         sentiment = "Neutral 😐"
#         css_class = "neutral"
#     else:
#         sentiment = "Negative 😞"
#         css_class = "negative"

#     return sentiment, confidence, css_class

# # ----------- UI ----------- #

# st.markdown("""
# <style>
# body {
#     background: linear-gradient(135deg, #f5f7fa, #e4ecf7);
# }
# .main-container {
#     max-width: 700px;
#     margin: auto;
#     margin-top: 40px;
#     padding: 30px;
#     background: white;
#     border-radius: 15px;
#     box-shadow: 0px 8px 25px rgba(0,0,0,0.1);
# }
# .title {
#     text-align: center;
#     font-size: 30px;
#     font-weight: bold;
#     background-color: #FFC107;
#     color: black;
#     padding: 12px;
#     border-radius: 10px;
# }
# .subtitle {
#     text-align: center;
#     color: #555;
#     font-size: 18px;
#     margin-top: 10px;
#     margin-bottom: 25px;
# }
# textarea {
#     background-color: #fafafa !important;
#     color: #000 !important;
#     border-radius: 10px !important;
#     border: 1px solid #ddd !important;
#     padding: 12px !important;
#     font-size: 16px !important;
# }
# textarea:focus {
#     border: 2px solid #FFC107 !important;
# }
# .stButton>button {
#     width: 100%;
#     background: linear-gradient(45deg, #ff6b6b, #ff8787);
#     color: white;
#     font-size: 18px;
#     font-weight: bold;
#     border-radius: 10px;
#     padding: 12px;
#     border: none;
# }
# .result-box {
#     padding: 18px;
#     border-radius: 12px;
#     text-align: center;
#     font-size: 22px;
#     font-weight: bold;
#     margin-top: 20px;
# }
# .positive { background: #e8f5e9; color: #2e7d32; }
# .neutral { background: #fff9c4; color: #f57f17; }
# .negative { background: #ffebee; color: #c62828; }
# </style>
# """, unsafe_allow_html=True)

# st.markdown('<div class="main-container">', unsafe_allow_html=True)

# st.markdown('<div class="title">Sentiment Analysis</div>', unsafe_allow_html=True)
# st.markdown('<div class="subtitle">Analyze customer product reviews</div>', unsafe_allow_html=True)

# st.markdown(
#     '<p style="font-size:25px; font-weight:bold;">Enter your review:</p>',
#     unsafe_allow_html=True
# )

# user_input = st.text_area("", height=150, placeholder="Type your review here...")

# if st.button("Analyze Sentiment"):
#     if user_input.strip() == "":
#         st.warning("Please enter a review!")
#     else:
#         sentiment, confidence, css_class = predict_review(user_input)

#         st.markdown(f"""
#         <div class="result-box {css_class}">
#             {sentiment} <br>
#             Confidence: {confidence:.4f}
#         </div>
#         """, unsafe_allow_html=True)

# st.markdown('</div>', unsafe_allow_html=True)