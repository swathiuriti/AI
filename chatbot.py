import streamlit as st
import nltk
nltk.download('punkt_tab') 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faq_dataset = {
    "what is your return policy?": "You can return any product within 30 days of purchase for a full refund.",
    "how long does shipping take?": "Standard shipping takes 3-5 business days. Express shipping takes 1-2 days.",
    "how can i track my order?": "Once your order ships, we will email you a tracking link to monitor your delivery.",
    "what payment methods do you accept?": "We accept Visa, Mastercard, PayPal, and Apple Pay.",
    "how do i contact customer support?": "You can reach our support team via email at support@example.com or call 1-800-555-0199."
}

def preprocess(text):
    return " ".join(nltk.word_tokenize(text.lower()))

st.title("💬 FAQ Customer Support Chatbot")
st.write("Ask me anything about our store policy!")

user_query = st.text_input("You: ", placeholder="Type your question here...")

if user_query:
    faq_questions = list(faq_dataset.keys())
    cleaned_questions = [preprocess(q) for q in faq_questions]
    cleaned_user_query = preprocess(user_query)
    
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(cleaned_questions + [cleaned_user_query])
    
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])[0]
    
    best_match_idx = similarity_scores.argsort()[-1]
    highest_score = similarity_scores[best_match_idx]
    
    st.write("---")
    if highest_score > 0.3:  
        matched_question = faq_questions[best_match_idx]
        st.info(f"**Bot:** {faq_dataset[matched_question]}")
    else:
        st.error("**Bot:** I am sorry, I couldn't find an answer to that specific question. Please try rephrasing or contact support.")