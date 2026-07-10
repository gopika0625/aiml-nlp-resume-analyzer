import streamlit as st
from PyPDF2 import PdfReader
import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page settings
st.set_page_config(page_title="NLP Resume Analyzer", layout="centered")

st.title("📄 NLP Resume Analyzer")
st.write("Analyze your resume against a job description using NLP-based similarity matching.")

# Job roles and skills
roles = {
    "Data Scientist": [
        "python", "machine learning", "data science",
        "numpy", "pandas", "sql"
    ],
    "Web Developer": [
        "html", "css", "javascript",
        "react", "node", "mongodb"
    ],
    "Software Engineer": [
        "java", "c++", "data structures",
        "algorithms", "sql"
    ]
}

# Select role
role = st.selectbox("Select Job Role", list(roles.keys()))

# Job description input
job_description = st.text_area(
    "Paste the Job Description",
    placeholder=(
        "Example: Looking for a Python developer with SQL, "
        "Pandas, machine learning, problem-solving and communication skills."
    )
)

# Upload PDF
uploaded_file = st.file_uploader("Upload your resume (PDF)", type="pdf")

if uploaded_file:
    reader = PdfReader(uploaded_file)
    text = ""

    for page in reader.pages:
        extracted_text = page.extract_text()
        if extracted_text:
            text += extracted_text

    text = text.lower()

    skills = roles[role]

    # Rule-based skill extraction
    found_skills = [skill for skill in skills if skill in text]
    missing_skills = [skill for skill in skills if skill not in text]

    # NLP-based resume and job-description similarity score
    if job_description.strip():
        vectorizer = TfidfVectorizer(stop_words="english")
        vectors = vectorizer.fit_transform([text, job_description.lower()])

        similarity = cosine_similarity(vectors[0], vectors[1])[0][0]
        score = int(similarity * 100)

        st.subheader("🤖 NLP Resume–Job Description Match Score")
        st.progress(score)
        st.write(f"Match Score: {score}%")

    else:
        # Fallback score when no job description is entered
        score = int((len(found_skills) / len(skills)) * 100)

        st.subheader("📊 Resume Skill Match Score")
        st.progress(score)
        st.write(f"Score: {score}%")
        st.info("Paste a job description to generate the NLP-based match score.")

    st.subheader("✅ Skills Found")
    if found_skills:
        st.write(", ".join(found_skills))
    else:
        st.write("No matching skills found for this role.")

    st.subheader("❌ Missing Skills")
    if missing_skills:
        st.write(", ".join(missing_skills))
    else:
        st.success("All listed role skills were found in the resume.")

    st.subheader("💡 Suggestions")
    if score > 70:
        st.success("Strong match! Your resume aligns well with the selected role.")
    elif score > 40:
        st.warning("Moderate match. Add more relevant skills and project details.")
    else:
        st.error("Low match. Improve your resume by adding relevant skills, tools, and experience.")

    # Save results
    with open("results.txt", "a") as f:
        f.write(
            f"{datetime.datetime.now()} | "
            f"Role: {role} | "
            f"Score: {score}% | "
            f"NLP Used: {bool(job_description.strip())}\n"
        )

# Show previous results
if st.checkbox("Show Previous Results"):
    try:
        with open("results.txt", "r") as f:
            st.text(f.read())
    except FileNotFoundError:
        st.write("No history available yet.")