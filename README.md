# Smart Resume Skill Analyzer (Python + NLP)

This project analyzes a resume and a job description to calculate skill match
percentage and AI-based similarity using Natural Language Processing (NLP).

## Features
- Resume and Job Description parsing
- Skill extraction using keyword matching
- Skill match percentage calculation
- AI-based similarity scoring using TF-IDF and cosine similarity

## Technologies Used
- Python
- scikit-learn
- NLP (TF-IDF, Cosine Similarity)

## Project Structure
resume-skill-analyzer/
├── main.py
├── resume.txt
├── job_description.txt
├── requirements.txt
└── README.md

## How to Run
1. Install dependencies:
   pip install -r requirements.txt

2. Add resume content to `resume.txt`
3. Add job description content to `job_description.txt`
4. Run the project:
   python main.py

## Future Improvements
- Text preprocessing and cleaning
- Skill synonym matching
- Web interface using Flask
