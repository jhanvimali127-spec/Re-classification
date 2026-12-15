
import streamlit as st
import pickle
import re
import os
import glob
import tempfile
import nltk
import fitz
import docx2txt

from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


st.set_page_config(
    page_title="AI Resume Classification",
    page_icon="📄",
    layout="wide"
)


@st.cache_resource
def setup_nltk():
    for resource in [
        "stopwords", "punkt", "punkt_tab",
        "wordnet", "omw-1.4",
        "averaged_perceptron_tagger_eng"
    ]:
        nltk.download(resource, quiet=True)

    return True


setup_nltk()

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# LOAD TRAINED MODEL
@st.cache_resource
def load_model():

    files = glob.glob("resume_classifier_artifacts*.pkl")

    if not files:
        raise FileNotFoundError(
            "resume_classifier_artifacts.pkl not found."
        )

    with open(files[0], "rb") as f:
        artifacts = pickle.load(f)

    return artifacts["model"]


try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Model loading error: {e}")


# EXTRACT RESUME TEXT
def extract_resume(uploaded_file):

    extension = os.path.splitext(uploaded_file.name)[1].lower()

    if extension == ".pdf":

        pdf = fitz.open(
            stream=uploaded_file.getvalue(),
            filetype="pdf"
        )

        text = "\n".join(page.get_text() for page in pdf)
        pdf.close()

        return text

    elif extension == ".docx":

        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".docx"
        ) as temp:

            temp.write(uploaded_file.getvalue())
            path = temp.name

        try:
            return docx2txt.process(path)
        finally:
            os.remove(path)

    raise ValueError("Upload a PDF or DOCX file.")


# TEXT PREPROCESSING
def clean_text(text):

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    cleaned = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return " ".join(cleaned)


# CANDIDATE NAME

def extract_name(text):

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    excluded_words = {
        "classification", "internal", "confidential",
        "resume", "curriculum", "vitae", "profile",
        "experience", "education", "skills",
        "objective", "summary", "contact",
        "phone", "email", "address", "developer"
    }

    for line in lines[:40]:

        line = re.sub(
            r'[^a-zA-Z .\'-]',
            ' ',
            line
        ).strip()

        words = line.split()

        if not 1 <= len(words) <= 4:
            continue

        lower_words = {word.lower() for word in words}

        if lower_words & excluded_words:
            continue

        if any(len(word) < 2 for word in words):
            continue

        if len(words) == 1 and len(line) < 4:
            continue

        if not all(word[0].isupper() for word in words):
            continue

        return line

    return "Name not identified"



# EXPERIENCE
def extract_experience(text):

    patterns = [
        r"(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)\s+of\s+(?:total\s+)?experience",
        r"experience\s*[:\-]?\s*(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)",
        r"(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)"
    ]

    for pattern in patterns:

        match = re.search(
            pattern, text, re.IGNORECASE
        )

        if match:
            return match.group(1) + " years"

    if re.search(
        r"\bfresher\b|\bentry.level\b",
        text,
        re.IGNORECASE
    ):
        return "Fresher"

    return "Not clearly mentioned"


# STREAMLIT INTERFACE
st.title("📄 AI Resume Classification System")

st.write(
    "Upload a resume to identify candidate information "
    "and predict its professional category."
)

st.divider()

if model_loaded:

    st.success("Machine Learning model loaded successfully!")

    uploaded_file = st.file_uploader(
        "Choose a Resume",
        type=["pdf", "docx"]
    )

    if uploaded_file:

        st.success("Resume uploaded successfully!")

        if st.button(
            "Analyze Resume",
            type="primary"
        ):

            try:

                with st.spinner("Analyzing resume..."):

                    raw_text = extract_resume(uploaded_file)

                    if not raw_text.strip():
                        st.error("No readable text found.")
                        st.stop()

                    cleaned_text = clean_text(raw_text)

                    if not cleaned_text.strip():
                        st.error("No usable text found.")
                        st.stop()

                    # MODEL IS A COMPLETE PIPELINE.
                    # Pass text directly. Do not transform twice.
                    prediction = model.predict(
                        [cleaned_text]
                    )[0]

                    name = extract_name(raw_text)
                    experience = extract_experience(raw_text)

                st.divider()
                st.header("📊 Resume Analysis Results")

                col1, col2, col3 = st.columns(3)

                col1.metric("Candidate Name", name)
                col2.metric("Experience", experience)
                col3.metric("Predicted Category", str(prediction))

                st.success("Resume analysis completed!")

                with st.expander("View Original Resume Text"):
                    st.text(raw_text[:10000])

                with st.expander("View Preprocessed Text"):
                    st.text(cleaned_text[:10000])

            except Exception as e:
                st.error(f"Analysis error: {e}")

else:
    st.error("Model could not be loaded. Check your PKL file.")

st.divider()

st.caption(
    "Resume Classification | NLP | TF-IDF | SVM | Machine Learning"
)
