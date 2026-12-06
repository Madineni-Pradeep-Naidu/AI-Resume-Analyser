# AI-Resume-Analyser
# 📄 AI Resume Screening System

An AI-powered web application that automatically **ranks resumes against a job description** using NLP and machine learning — eliminating manual shortlisting effort.

🔗 **Live Demo:** [[https://your-app-name.streamlit.app](https://your-app-name.streamlit.app)](https://ai-resume-analyser-jrvhrmdhrtesssfgyq6zuf.streamlit.app/)

---

## 🚀 Overview

Recruiters often receive hundreds of resumes for a single opening. Manually screening them is slow, inconsistent, and error-prone. This project automates the process:

- Upload a **job description** (paste text or upload `.txt` / `.pdf`)
- Upload **multiple resumes** as PDFs
- The system extracts, cleans, and scores each resume against the JD
- Candidates are **ranked by match percentage** with a shortlist/reject status

Built with **Python, Pandas, Scikit-learn, and Streamlit**, deployed on **Streamlit Community Cloud**.

---

## ✨ Features

- 📥 **Upload-based workflow** — user provides JD and resumes directly in the browser
- 🧹 **NLP preprocessing** — lowercasing, punctuation removal, stopword filtering
- 📊 **TF-IDF + Cosine Similarity** scoring engine
- 🏆 **Ranked candidate table** with match percentages
- ✅ **Adjustable shortlist threshold** (default 60%)
- 📈 **Interactive bar chart** of match scores
- ⬇️ **CSV export** of results
- ⚡ **Fully automated** — no manual resume review

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3 |
| Data Handling | Pandas |
| ML / NLP | Scikit-learn, NLTK |
| PDF Parsing | PyPDF2 |
| Frontend / Dashboard | Streamlit |
| Deployment | Streamlit Community Cloud |

---

## 🧠 How It Works

Resumes (PDF) ──► Text Extraction ──► NLP Cleaning ──┐
├──► TF-IDF Vectors ──► Cosine Similarity ──► Ranking ──► Dashboard
Job Description ──► NLP Cleaning ──────────────────────┘


1. **Text Extraction** — `PyPDF2` pulls raw text from uploaded resume PDFs.
2. **NLP Cleaning** — lowercase, strip punctuation/numbers, remove stopwords and short tokens.
3. **Vectorization** — `TfidfVectorizer` converts all documents into weighted numeric vectors.
4. **Matching** — `cosine_similarity` computes the angle between each resume vector and the JD vector, producing a score from 0–100%.
5. **Ranking** — Candidates are sorted by match %, labeled shortlisted/rejected, and displayed.

---

## 📁 Project Structure
resume-screener/
├── app.py # Streamlit application
├── requirements.txt # Python dependencies
├── README.md # This file
