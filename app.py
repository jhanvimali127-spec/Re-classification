```python
import streamlit as st
import pandas as pd
import joblib
import re
import nltk
import fitz
import docx2txt

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Resume Classification",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Resume Classification System")
st.write(
    "Upload a resume to predict its job category, "
    "estimate experience and identify skills."
)


# --------------------------------
# 2. DOWNLOAD NLTK RESOURCES
# --------------------------------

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


stop_words, lemmatizer = load_nltk_resources()


# --------------------------------
# 3. LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_model():

    return joblib.load("Final_Decision_Tree_Model.pkl")


try:
    model = load_model()
    st.success("Decision Tree model loaded successfully!")

except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()


# --------------------------------
# 4. EXTRACT RESUME TEXT
# --------------------------------

def extract_resume_text(uploaded_file):

    file_name = uploaded_file.name.lower()

    if file_name.endswith(".pdf"):

        pdf_document = fitz.open(
            stream=uploaded_file.read(),
            filetype="pdf"
        )

        text = ""

        for page in pdf_document:
            text += page.get_text() + "\n"

        return text

    elif file_name.endswith(".docx"):

        text = docx2txt.process(uploaded_file)
        return text

    elif file_name.endswith(".txt"):

        return uploaded_file.read().decode(
            "utf-8",
            errors="ignore"
        )

    else:
        raise ValueError(
            "Please upload a PDF, DOCX or TXT resume."
        )


# --------------------------------
# 5. TEXT PREPROCESSING
# --------------------------------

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


# --------------------------------
# 6. EXPERIENCE EXTRACTION
# --------------------------------

def extract_experience(text):

    text = text.lower()

    patterns = [
        r"(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)\s+of\s+experience",
        r"experience\s*[:\-]?\s*(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)",
        r"(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)\s+experience"
    ]

    for pattern in patterns:

        matches = re.findall(pattern, text)

        if matches:

            years = [float(value) for value in matches]

            return max(years)

    return None


# --------------------------------
# 7. SKILL EXTRACTION
# --------------------------------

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


# --------------------------------
# 8. FILE UPLOADER
# --------------------------------

st.subheader("Upload Your Resume")

uploaded_file = st.file_uploader(
    "Choose a resume",
    type=["pdf", "docx", "txt"]
)


# --------------------------------
# 9. PREDICTION
# --------------------------------

if uploaded_file is not None:

    if st.button("Analyze Resume", type="primary"):

        try:

            with st.spinner("Analyzing resume..."):

                resume_text = extract_resume_text(
                    uploaded_file
                )

                if not resume_text.strip():
                    st.error(
                        "No readable text found. "
                        "Please upload a text-based PDF or DOCX."
                    )
                    st.stop()

                processed_text = preprocess_resume(
                    resume_text
                )

                prediction = model.predict(
                    [processed_text]
                )[0]

                experience = extract_experience(
                    resume_text
                )

                skills = extract_skills(
                    resume_text
                )

            # --------------------------------
            # 10. DISPLAY RESULTS
            # --------------------------------

            st.divider()

            st.header("Resume Analysis Results")

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Predicted Category")

                st.success(str(prediction))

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

            # --------------------------------
            # 11. DISPLAY SKILLS
            # --------------------------------

            st.divider()

            st.subheader("Extracted Skills")

            if skills:

                st.write(", ".join(skills))

            else:

                st.info("No listed skills were detected.")

            # --------------------------------
            # 12. RESUME TEXT PREVIEW
            # --------------------------------

            st.divider()

            with st.expander("View Extracted Resume Text"):

                st.text_area(
                    "Resume Content",
                    resume_text,
                    height=300
                )

            # --------------------------------
            # 13. PREDICTION REPORT
            # --------------------------------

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

            st.success("Resume analysis completed!")

        except Exception as e:

            st.error(f"Error analyzing resume: {e}")


st.divider()

st.caption(
    "AI Resume Classification System | "
    "Machine Learning Project | Decision Tree"
)

st.caption(
    "Note: Experience is estimated using explicit "
    "experience statements. It may not capture every "
    "employment period. Always verify extracted information."
)
```
