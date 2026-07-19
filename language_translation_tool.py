import streamlit as st
from googletrans import Translator

translator = Translator()

LANGUAGES = {
    'English': 'en',
    'Hindi': 'hi',
    'French': 'fr',
    'Spanish': 'es',
    'German': 'de'
}

st.title("🌐 Language Translation Tool")
st.write("Translate text smoothly between multiple languages.")

source_text = st.text_area("Enter text to translate:", "Hello, how are you?")
src_lang = st.selectbox("Select Source Language:", list(LANGUAGES.keys()), index=0)
target_lang = st.selectbox("Select Target Language:", list(LANGUAGES.keys()), index=1)

if st.button("Translate"):
    if source_text.strip():
        try:
            translated = translator.translate(
                source_text, 
                src=LANGUAGES[src_lang], 
                dest=LANGUAGES[target_lang]
            )
            
            st.success("### Translated Text:")
            st.write(translated.text)
            
        except Exception as e:
            st.error(f"Error during translation: {e}")
    else:
        st.warning("Please enter some text to translate.")