
import streamlit as st
import pickle
import re
import os
import glob
import tempfile
import nltk
import fitz
import docx2txt

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AI Resume Classification",
    page_icon="📄",
    layout="wide"
)


# =====================================
# 2. NLTK SETUP
# =====================================

@st.cache_resource
def setup_nltk():

    resources = [
        "stopwords",
        "punkt",
        "punkt_tab",
        "wordnet",
        "omw-1.4"
    ]

    for resource in resources:
        nltk.download(resource, quiet=True)


setup_nltk()

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# =====================================
# 3. LOAD TRAINED MODEL
# =====================================

@st.cache_resource
def load_model():

    files = glob.glob(
        "resume_classifier_artifacts*.pkl"
    )

    if not files:
        raise FileNotFoundError(
            "Trained model file not found."
        )

    with open(files[0], "rb") as file:
        artifacts = pickle.load(file)

    return artifacts["model"]


try:
    model = load_model()
    model_loaded = True

except Exception as error:
    model_loaded = False
    st.error(f"Model loading error: {error}")


# =====================================
# 4. EXTRACT RESUME TEXT
# =====================================

def extract_resume(uploaded_file):

    extension = os.path.splitext(
        uploaded_file.name
    )[1].lower()

    if extension == ".pdf":

        pdf = fitz.open(
            stream=uploaded_file.getvalue(),
            filetype="pdf"
        )

        text = ""

        for page in pdf:
            text += page.get_text() + "\n"

        pdf.close()

        return text

    elif extension == ".docx":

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

    raise ValueError("Upload PDF or DOCX only.")


# =====================================
# 5. TEXT PREPROCESSING
# =====================================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"\S+@\S+",
        " ",
        text
    )

    text = re.sub(
        r"<.*?>",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return " ".join(tokens)


# =====================================
# 6. EXPERIENCE EXTRACTION
# =====================================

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

    if re.search(
        r"\bfresher\b|\bentry.level\b",
        text,
        re.IGNORECASE
    ):
        return "Fresher"

    return "Not clearly mentioned"


# =====================================
# 7. STREAMLIT INTERFACE
# =====================================

st.title("📄 AI Resume Classification System")

st.write(
    "Upload a resume to automatically identify "
    "its professional category and experience."
)

st.divider()


# =====================================
# 8. UPLOAD RESUME
# =====================================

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
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner("Analyzing resume..."):

                    # Extract text
                    raw_text = extract_resume(
                        uploaded_file
                    )

                    if not raw_text.strip():

                        st.error(
                            "No readable text found."
                        )
                        st.stop()

                    # Preprocess text
                    cleaned_text = clean_text(
                        raw_text
                    )

                    if not cleaned_text.strip():

                        st.error(
                            "No usable resume text found."
                        )
                        st.stop()

                    # Predict category
                    # Model is a complete Pipeline.
                    # Do not transform text separately.

                    prediction = model.predict(
                        [cleaned_text]
                    )[0]

                    # Extract experience
                    experience = extract_experience(
                        raw_text
                    )

                # =====================================
                # 9. DISPLAY RESULTS
                # =====================================

                st.divider()

                st.header("📊 Resume Analysis Results")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Experience",
                    experience
                )

                col2.metric(
                    "Predicted Category",
                    str(prediction)
                )

                st.success(
                    "Resume analysis completed successfully!"
                )

                st.subheader("Resume Information")

                st.write(
                    "**Uploaded File:**",
                    uploaded_file.name
                )

                st.write(
                    "**Total Words:**",
                    len(raw_text.split())
                )

                with st.expander(
                    "View Original Resume Text"
                ):
                    st.text(raw_text[:10000])

                with st.expander(
                    "View Preprocessed Text"
                ):
                    st.text(cleaned_text[:10000])

            except Exception as error:

                st.error(
                    f"Analysis error: {error}"
                )

else:

    st.error(
        "Model could not be loaded. "
        "Check your PKL file in GitHub."
    )


# =====================================
# 10. FOOTER
# =====================================

st.divider()

st.caption(
    "Resume Classification System | "
    "NLP | TF-IDF | SVM | Machine Learning"
)
