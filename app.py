import streamlit as st
import pandas as pd
import joblib
import re
import nltk
import fitz
import docx2txt
import subprocess
import tempfile
import os
import html

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RESUME CLASSIFICATION",
    page_icon="📄",
    layout="wide"
)

st.title("📄 RESUME CLASSIFICATION")

st.write(
    "Upload a resume to predict its job category, "
    "estimate experience and identify skills."
)

st.divider()


# ==========================================
# 2. CATEGORIES
# ==========================================

EXPECTED_CATEGORIES = {
    "peoplesoft resume",
    "react developer",
    "sql developer",
    "workday"
}


# ==========================================
# 3. NLTK RESOURCES
# ==========================================

@st.cache_resource
def load_nltk_resources():

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)

    return (
        set(stopwords.words("english")),
        WordNetLemmatizer()
    )


try:
    stop_words, lemmatizer = load_nltk_resources()

except Exception as e:
    st.error(f"Could not load text-processing resources: {e}")
    st.stop()


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    return joblib.load("Final_Decision_Tree_Model.pkl")


try:
    model = load_model()

    if not hasattr(model, "classes_"):
        st.error(
            "The saved model does not expose class labels. "
            "Please check your trained model file."
        )
        st.stop()

    model_categories = {
        str(category).strip().lower()
        for category in model.classes_
    }

    if model_categories != EXPECTED_CATEGORIES:
        st.error(
            "The model categories do not match the four "
            "expected categories. Check the labels used "
            "during model training."
        )
        st.write("Categories found in model:", list(model.classes_))
        st.stop()

    st.success("Decision Tree model loaded successfully!")

except Exception as e:
    st.error(
        "Could not load the trained model. "
        "This may be caused by a scikit-learn version "
        "mismatch between training and deployment."
    )
    st.code(str(e))
    st.info(
        "Use the same scikit-learn version that was used "
        "to train and save Final_Decision_Tree_Model.pkl."
    )
    st.stop()


# ==========================================
# 5. EXTRACT TEXT FROM RESUME
# ==========================================

def extract_resume_text(uploaded_file):

    file_name = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    if file_name.endswith(".pdf"):

        pdf_document = fitz.open(
            stream=file_bytes,
            filetype="pdf"
        )

        text = ""

        for page in pdf_document:
            text += page.get_text() + "\n"

        pdf_document.close()

        return text

    elif file_name.endswith(".docx"):

        with tempfile.NamedTemporaryFile(
            suffix=".docx",
            delete=False
        ) as temp_file:

            temp_file.write(file_bytes)
            temp_path = temp_file.name

        try:
            return docx2txt.process(temp_path)

        finally:
            os.remove(temp_path)

    elif file_name.endswith(".doc"):

        with tempfile.NamedTemporaryFile(
            suffix=".doc",
            delete=False
        ) as temp_file:

            temp_file.write(file_bytes)
            temp_path = temp_file.name

        try:
            result = subprocess.run(
                ["antiword", temp_path],
                capture_output=True,
                text=True,
                timeout=30
            )

            if result.returncode != 0:
                raise ValueError(
                    "Could not read this DOC file. "
                    "Try saving it as DOCX and uploading again."
                )

            return result.stdout

        except FileNotFoundError:
            raise ValueError(
                "DOC extraction is unavailable on the server. "
                "Install antiword using packages.txt or "
                "upload the document as DOCX."
            )

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    elif file_name.endswith(".txt"):

        return file_bytes.decode(
            "utf-8",
            errors="ignore"
        )

    elif file_name.endswith(".rtf"):

        raw_text = file_bytes.decode(
            "utf-8",
            errors="ignore"
        )

        raw_text = re.sub(
            r"\\'[0-9a-fA-F]{2}",
            " ",
            raw_text
        )

        raw_text = re.sub(
            r"\\[a-zA-Z]+-?\d* ?",
            " ",
            raw_text
        )

        raw_text = re.sub(
            r"[{}]",
            " ",
            raw_text
        )

        return raw_text

    else:
        raise ValueError("Unsupported file format.")


# ==========================================
# 6. TEXT PREPROCESSING
# ==========================================

def preprocess_resume(text):

    text = text.lower()

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    tokens = word_tokenize(text)

    filtered_words = [
        word for word in tokens
        if word not in stop_words
    ]

    lemmatized_words = [
        lemmatizer.lemmatize(word)
        for word in filtered_words
    ]

    return " ".join(lemmatized_words)


# ==========================================
# 7. EXPERIENCE EXTRACTION
# ==========================================

def extract_experience(text):

    text = text.lower()

    patterns = [
        r"(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)\s+of\s+experience",
        r"experience\s*[:\-]?\s*(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)",
        r"(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)\s+experience"
    ]

    matches_found = []

    for pattern in patterns:

        matches = re.findall(pattern, text)

        for value in matches:
            matches_found.append(float(value))

    if matches_found:
        return max(matches_found)

    return None


# ==========================================
# 8. SKILL EXTRACTION
# ==========================================

SKILLS = [
    "Python", "Java", "JavaScript",
    "React", "ReactJS", "HTML", "CSS",
    "Bootstrap", "Redux",
    "SQL", "MySQL", "SQL Server",
    "Database", "Stored Procedure",
    "SSIS", "ETL",
    "Oracle", "PeopleSoft", "FSCM",
    "Application Designer",
    "Workday", "Workday HCM",
    "EIB", "Business Process",
    "Core Connector", "XSLT",
    "Excel", "Power BI", "Tableau",
    "Machine Learning", "Data Analysis"
]


def extract_skills(text):

    text_lower = text.lower()

    found_skills = []

    for skill in SKILLS:

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(skill.lower())
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, text_lower):
            found_skills.append(skill)

    return found_skills


# ==========================================
# 9. RESUME UPLOADER
# ==========================================

st.subheader("Upload Your Resume")

uploaded_file = st.file_uploader(
    "Choose your resume",
    type=["pdf", "doc", "docx", "txt", "rtf"],
    help="Supported formats: PDF, DOC, DOCX, TXT and RTF."
)


# ==========================================
# 10. ANALYZE RESUME
# ==========================================

if uploaded_file is not None:

    st.info(f"Selected file: {uploaded_file.name}")

    if st.button("Analyze Resume", type="primary"):

        try:

            with st.spinner("Analyzing resume..."):

                resume_text = extract_resume_text(uploaded_file)

                if not resume_text.strip():
                    st.error(
                        "No readable text was found in this resume. "
                        "Please upload another file."
                    )
                    st.stop()

                processed_text = preprocess_resume(resume_text)

                if not processed_text.strip():
                    st.error(
                        "No usable text was found after preprocessing."
                    )
                    st.stop()

                prediction = str(
                    model.predict([processed_text])[0]
                )

                experience = extract_experience(resume_text)

                skills = extract_skills(resume_text)

            # ==================================
            # 11. DISPLAY RESULTS
            # ==================================

            st.divider()

            st.header("Resume Analysis Results")

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Predicted Category")
                st.success(prediction)

            with col2:

                st.subheader("Estimated Experience")

                if experience is not None:

                    st.metric(
                        "Experience",
                        f"{experience:g} years"
                    )

                else:

                    st.info(
                        "Experience could not be identified "
                        "from the resume text."
                    )

            # ==================================
            # 12. DISPLAY SKILLS
            # ==================================

            st.divider()

            st.subheader("Extracted Skills")

            if skills:

                st.write(", ".join(skills))

            else:

                st.info("No listed skills were detected.")

            # ==================================
            # 13. RESUME TEXT PREVIEW
            # ==================================

            st.divider()

            with st.expander("View Extracted Resume Text"):

                st.text_area(
                    "Resume Content",
                    resume_text,
                    height=300
                )

            # ==================================
            # 14. DOWNLOAD REPORT
            # ==================================

            report = pd.DataFrame([{
                "Filename": uploaded_file.name,
                "Predicted Category": prediction,
                "Estimated Experience": (
                    f"{experience:g} years"
                    if experience is not None
                    else "Not identified"
                ),
                "Extracted Skills": ", ".join(skills)
            }])

            st.divider()

            st.subheader("Download Report")

            st.download_button(
                label="Download Resume Analysis CSV",
                data=report.to_csv(index=False).encode("utf-8"),
                file_name="resume_analysis.csv",
                mime="text/csv"
            )

            st.success("Resume analysis completed successfully!")

        except Exception as e:

            st.error(f"Error analyzing resume: {e}")


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.caption(
    "RESUME CLASSIFICATION | "
    "Machine Learning Project | Decision Tree"
)

st.caption(
    "Note: Experience is estimated from explicit "
    "experience statements and may not include every "
    "employment period. Please verify the result."
)
