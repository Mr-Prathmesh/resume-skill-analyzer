import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# Utility Functions
# -----------------------------

def read_file(filename: str) -> str:
    """Read text file and return lowercase content."""
    with open(filename, "r", encoding="utf-8") as file:
        return file.read().lower()


def clean_text(text: str) -> str:
    """Clean text by removing numbers, symbols, and extra spaces."""
    text = text.lower()
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_skills(text: str, skills: list) -> set:
    """Extract matching skills from text."""
    return {skill for skill in skills if skill in text}


# -----------------------------
# Main Logic
# -----------------------------

def main():
    # Skill database
    skills = [
        "python", "java", "c#", "asp.net", "asp.net mvc",
        ".net", ".net web api",
        "sql", "sql server", "mysql",
        "html", "css", "javascript",
        "machine learning", "deep learning",
        "data analysis", "numpy", "pandas",
        "scikit-learn", "tensorflow", "nlp"
    ]

    # Read files
    resume_text = read_file("resume.txt")
    jd_text = read_file("job_description.txt")

    # Extract skills
    resume_skills = extract_skills(resume_text, skills)
    jd_skills = extract_skills(jd_text, skills)

    # Skill comparison
    matched_skills = resume_skills & jd_skills
    missing_skills = jd_skills - resume_skills

    match_percentage = (
        (len(matched_skills) / len(jd_skills)) * 100
        if jd_skills else 0
    )

    # Output: Rule-based results
    print("\nResume Skills Detected:", resume_skills)
    print("Job Description Skills Detected:", jd_skills)
    print("\nMatched Skills:", matched_skills)
    print("Missing Skills:", missing_skills)
    print(f"Match Percentage: {match_percentage:.2f}%")

    # -----------------------------
    # AI / NLP Similarity (Skills Only)
    # -----------------------------

    resume_skill_text = " ".join(resume_skills)
    jd_skill_text = " ".join(jd_skills)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    tfidf_matrix = vectorizer.fit_transform(
        [resume_skill_text, jd_skill_text]
    )

    similarity_score = (
        cosine_similarity(tfidf_matrix[0], tfidf_matrix[1])[0][0] * 100
    )

    print(f"\nAI Resume–Job Similarity Score: {similarity_score:.2f}%")


# -----------------------------
# Entry Point
# -----------------------------

if __name__ == "__main__":
    main()
