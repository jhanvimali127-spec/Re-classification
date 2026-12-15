
import streamlit as st
import pickle
import re
import fitz
import docx2txt
import tempfile
import os

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Resume Classification",
    page_icon="📄",
    layout="wide"
)

# --------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_artifacts():

    with open("resume_classifier_artifacts (4).pkl", "rb") as file:
        artifacts = pickle.load(file)

    model = artifacts["model"]
    vectorizer = artifacts["tfidf_vectorizer"]

    return model, vectorizer


model, vectorizer = load_artifacts()


# --------------------------------
# 3. EXTRACT TEXT FROM RESUME
# --------------------------------

def extract_resume(uploaded_file):

    extension = uploaded_file.name.split(".")[-1].lower()

    if extension == "pdf":

        pdf = fitz.open(
            stream=uploaded_file.getvalue(),
            filetype="pdf"
        )

        text = ""

        for page in pdf:
            text += page.get_text() + "\n"

        pdf.close()

        return text

    elif extension == "docx":

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".docx"
        ) as temp:

            temp.write(uploaded_file.getvalue())
            temp_path = temp.name

        try:
            text = docx2txt.process(temp_path)
        finally:
            os.remove(temp_path)

        return text

    return ""


# --------------------------------
# 4. PREPROCESS RESUME
# --------------------------------

def preprocess_text(text):

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------
# 5. EXTRACT CANDIDATE NAME
# --------------------------------

def extract_name(text):

    lines = [
        line.strip()
        for line in text.split("\n")
        if line.strip()
    ]

    for line in lines[:8]:

        line = re.sub(
            r"[^a-zA-Z .'-]",
            "",
            line
        ).strip()

        words = line.split()

        if (
            2 <= len(words) <= 4
            and all(len(word) > 1 for word in words)
        ):
            return line

    return "Not identified"


# --------------------------------
# 6. EXTRACT EXPERIENCE
# --------------------------------

def extract_experience(text):

    patterns = [
        r"(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)\s+of\s+(?:total\s+)?experience",
        r"experience\s*[:\-]?\s*(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)",
        r"(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:
            return match.group(1) + " years"

    if re.search(r"\bfresher\b|\bentry.level\b", text, re.I):
        return "Fresher"

    return "Not clearly mentioned"


# --------------------------------
# 7. STREAMLIT INTERFACE
# --------------------------------

st.title("📄 AI Resume Classification System")

st.write(
    "Upload a resume and automatically identify "
    "the candidate information and resume category."
)

st.divider()

uploaded_file = st.file_uploader(
    "Choose a Resume",
    type=["pdf", "docx"]
)


# --------------------------------
# 8. PREDICTION
# --------------------------------

if uploaded_file:

    st.success("Resume uploaded successfully!")

    if st.button("Analyze Resume", type="primary"):

        with st.spinner("Analyzing resume..."):

            try:

                # Extract text
                raw_text = extract_resume(uploaded_file)

                if not raw_text.strip():

                    st.error("No readable text found.")

                else:

# --------------------------------
# PREDICTION
# --------------------------------

from sklearn.pipeline import Pipeline

if isinstance(model, Pipeline):

    # Pipeline handles text vectorization internally
    prediction = model.predict([cleaned_text])[0]

else:

    # Separate vectorizer and classifier
    features = vectorizer.transform([cleaned_text])

    prediction = model.predict(features)[0]

                    

                    

            

                    # Candidate information
                    name = extract_name(raw_text)

                    experience = extract_experience(raw_text)

                    # Display results
                    st.divider()

                    st.header("Resume Analysis Results")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Candidate Name",
                        name
                    )

                    col2.metric(
                        "Experience",
                        experience
                    )

                    col3.metric(
                        "Predicted Category",
                        str(prediction)
                    )

                    st.success(
                        "Resume classification completed!"
                    )

                    with st.expander("View Extracted Resume Text"):
                        st.text(raw_text[:10000])

            except Exception as e:

                st.error(f"An error occurred: {e}")
