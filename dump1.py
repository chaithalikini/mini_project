import random
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# --------------------------
# 1. Sample Intents & Responses
# --------------------------
intents = {
    "admission": [
        "How do I apply for admission?",
        "Tell me about the admission process",
        "How to get into the college?"
    ],
    "fees": [
        "What is the fee structure?",
        "Tell me about the tuition fees",
        "How much does it cost?"
    ],
    "hostel": [
        "Is hostel available?",
        "Tell me about hostel facilities",
        "Do you provide accommodation?"
    ],
    "noanswer": [
        "I'm sorry, I didn't understand that. Please try asking differently."
    ]
}

responses = {
    "admission": [
        "You can apply through our official website. Admissions open in June every year.",
        "Admission process includes filling the form online and appearing for the entrance test."
    ],
    "fees": [
        "The annual fee structure is around ₹1,00,000 including all facilities.",
        "Fees vary by course. Please check the college website for detailed info."
    ],
    "hostel": [
        "Yes, hostel facilities are available for both boys and girls.",
        "We have separate, well-maintained hostels with Wi-Fi and mess facilities."
    ],
    "noanswer": [
        "I'm not sure about that. Can you please rephrase your question?",
        "Sorry, I don't have information on that topic."
    ]
}

# --------------------------
# 2. Model Training
# --------------------------
X, y = [], []
for intent, patterns in intents.items():
    for pattern in patterns:
        X.append(pattern)
        y.append(intent)

vectorizer = TfidfVectorizer()
X_vectors = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_vectors, y)

def predict_intent(user_input):
    user_vector = vectorizer.transform([user_input])
    return model.predict(user_vector)[0]

def get_response(intent):
    return random.choice(responses.get(intent, responses["noanswer"]))

# --------------------------
# 3. Streamlit App UI
# --------------------------
st.set_page_config(page_title="🎓 College Chatbot", page_icon="🤖")
st.title("🎓 College Chatbot Assistant")
st.markdown("Ask me anything about the college – courses, admissions, fees, hostels, and more!")

# Store chat history
if "history" not in st.session_state:
    st.session_state.history = []

# Input box
with st.form("chat_form", clear_on_submit=True):
    user_input = st.text_input("You:", "")
    submitted = st.form_submit_button("Send")

if submitted and user_input:
    intent = predict_intent(user_input)
    response = get_response(intent)

    # Add to session history
    st.session_state.history.append(("user", user_input))
    st.session_state.history.append(("bot", response))

# Display chat history
for sender, message in st.session_state.history:
    if sender == "user":
        st.markdown(f"""
        <div style='text-align: right; background-color: #DCF8C6; padding: 10px; margin: 5px; border-radius: 10px;'>
        <strong>You:</strong> {message}</div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style='text-align: left; background-color: #F1F0F0; padding: 10px; margin: 5px; border-radius: 10px;'>
        <strong>Bot:</strong> {message}</div>
        """, unsafe_allow_html=True)
