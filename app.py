import streamlit as st
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import io

# ---------- Setup ----------
nltk.download('stopwords', quiet=True)
STOP_WORDS = set(stopwords.words('english'))

st.set_page_config(page_title="AI Resume Screener", page_icon="📄", layout="wide")

# ---------- Helpers ----------
def extract_text_from_pdf(file_bytes):
    """Extract text from an uploaded PDF (in-memory bytes)."""
    text = ""
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        for page in reader.pages:
            text += (page.extract_text() or "") + " "
    except Exception as e:
        st.warning(f"Could not read a PDF: {e}")
    return text


def clean_text(text):
    """NLP cleaning: lowercase, strip punctuation/numbers, remove stopwords."""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [w for w in text.split() if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)


def rank_resumes(jd_text, resumes_dict):
    """Return a ranked DataFrame given a JD string and {filename: raw_text}."""
    cleaned_jd = clean_text(jd_text)
    cleaned_resumes = {name: clean_text(txt) for name, txt in resumes_dict.items()}

    names = list(cleaned_resumes.keys())
    docs = list(cleaned_resumes.values()) + [cleaned_jd]

    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(docs)

    resume_vecs = tfidf[:-1]
    jd_vec = tfidf[-1]

    scores = cosine_similarity(resume_vecs, jd_vec).flatten()
    percents = [round(s * 100, 2) for s in scores]

    df = pd.DataFrame({"Candidate": names, "Match %": percents})
    df = df.sort_values("Match %", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", df.index + 1)
    return df


# ---------- UI ----------
st.title("📄 AI Resume Screening System")
st.caption("Upload a job description and multiple resumes — the system ranks candidates by match.")

col1, col2 = st.columns([1, 1])

# --- JD input: upload file OR paste text ---
with col1:
    st.subheader("1️⃣ Job Description")
    jd_file = st.file_uploader("Upload JD (.txt or .pdf)", type=["txt", "pdf"], key="jd")
    jd_text_input = st.text_area("…or paste the JD here", height=200)

# --- Resumes upload ---
with col2:
    st.subheader("2️⃣ Resumes")
    resume_files = st.file_uploader(
        "Upload one or more resumes (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        key="resumes",
    )

# ---------- Resolve JD text ----------
jd_text = ""
if jd_file is not None:
    if jd_file.name.lower().endswith(".pdf"):
        jd_text = extract_text_from_pdf(jd_file.read())
    else:
        jd_text = jd_file.read().decode("utf-8", errors="ignore")
elif jd_text_input.strip():
    jd_text = jd_text_input

# ---------- Run screening ----------
threshold = st.slider("Shortlist threshold (Match %)", 0, 100, 60)

if st.button("🚀 Rank Candidates", type="primary"):
    if not jd_text.strip():
        st.error("Please provide a job description (upload or paste).")
    elif not resume_files:
        st.error("Please upload at least one resume.")
    else:
        with st.spinner("Extracting text and scoring resumes…"):
            resumes = {}
            for f in resume_files:
                resumes[f.name] = extract_text_from_pdf(f.read())

            results = rank_resumes(jd_text, resumes)
            results["Status"] = results["Match %"].apply(
                lambda x: "✅ Shortlisted" if x >= threshold else "❌ Rejected"
            )

        st.success(f"Ranked {len(results)} candidates.")

        # Metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Resumes Processed", len(results))
        m2.metric("Shortlisted", (results["Status"].str.startswith("✅")).sum())
        m3.metric("Top Match", f"{results['Match %'].max()}%")

        # Table + chart
        st.subheader("🏆 Candidate Rankings")
        st.dataframe(results, use_container_width=True, hide_index=True)

        st.subheader("📊 Match % by Candidate")
        st.bar_chart(results.set_index("Candidate")["Match %"])

        # Download
        st.download_button(
            "⬇️ Download results as CSV",
            results.to_csv(index=False).encode("utf-8"),
            "resume_rankings.csv",
            "text/csv",
        )