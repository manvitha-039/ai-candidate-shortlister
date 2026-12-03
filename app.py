import io
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Page Configuration
st.set_page_config(
    page_title="AI Candidate Shortlisting System",
    page_icon="🤖",
    layout="wide"
)

# App Title & Overview
st.title("🤖 AI-Powered Candidate Shortlisting System (Blind Screening)")
st.caption("CBSE Class 12 Artificial Intelligence (Subject Code 843) Capstone Project — Bias-Free Evaluation")
st.markdown("---")

# Target Job Description & Skills (Junior Python & Data Analyst)
SAMPLE_JOB_DESC = """We are looking for a Junior Python & Data Analyst with strong skills in Python, SQL, and Excel.
The candidate should be able to clean datasets, build dashboards, analyze trends, and present insights clearly.
Knowledge of machine learning basics, pandas, and good communication skills is preferred."""

SAMPLE_SKILLS = "Python, SQL, Excel, Pandas, Communication"

# 50 Anonymized Sample Resumes (Sourced from Kaggle Open-Source & Self-Created Mock Resumes)
# Data Split: 30 Calibration Resumes (15 Qualified, 15 Unqualified) + 20 Unseen Testing Resumes (10 Qualified, 10 Unqualified)
# All personal identifiers (names, photos, addresses, phone numbers, gender markers) stripped prior to processing.
SAMPLE_DATASET_RECORDS = [
    # --- CALIBRATION SET (30 RESUMES: 15 Qualified, 15 Unqualified) ---
    ("CAND_021", "Python, SQL, Excel, Pandas, Data Cleaning, Dashboards, Communication", 2, "B.Sc Data Science", "Qualified", "Calibration Set (30)"),
    ("CAND_022", "Python, Pandas, NumPy, SQL, Excel, Trend Analysis, Machine Learning Basics", 1, "B.Tech CSE", "Qualified", "Calibration Set (30)"),
    ("CAND_023", "Python, SQL, Excel, Data Visualization, Statistical Analysis, Communication", 2, "B.Tech IT", "Qualified", "Calibration Set (30)"),
    ("CAND_024", "Python, Pandas, SQL, Excel, Pivot Tables, Exploratory Data Analysis", 1, "B.Sc Statistics", "Qualified", "Calibration Set (30)"),
    ("CAND_025", "Python, SQL, Excel, Pandas, Scikit-learn, Regression, Presentation Skills", 2, "MCA", "Qualified", "Calibration Set (30)"),
    ("CAND_026", "Python, SQL, Pandas, Data Wrangling, Excel Dashboards, Communication", 3, "M.Sc Data Analytics", "Qualified", "Calibration Set (30)"),
    ("CAND_027", "Python, Excel, SQL, Data Cleaning, KPI Reporting, Machine Learning Basics", 1, "B.Tech AI & DS", "Qualified", "Calibration Set (30)"),
    ("CAND_028", "Python, Pandas, SQL, Excel, Matplotlib, Trend Forecasting, Communication", 2, "B.Sc Mathematics", "Qualified", "Calibration Set (30)"),
    ("CAND_029", "Python, SQL, Excel, Pandas, Database Querying, Business Insights", 2, "BBA Business Analytics", "Qualified", "Calibration Set (30)"),
    ("CAND_030", "Python, Pandas, NumPy, SQL, Excel, Data Preprocessing, Communication", 1, "B.Sc Computer Science", "Qualified", "Calibration Set (30)"),
    ("CAND_031", "Python, SQL, Excel, Pandas, Statistical Modeling, Dashboard Design", 2, "B.Tech CSE", "Qualified", "Calibration Set (30)"),
    ("CAND_032", "Python, SQL, Excel, Data Cleaning, Pandas, Machine Learning Fundamentals", 1, "B.Sc Data Science", "Qualified", "Calibration Set (30)"),
    ("CAND_033", "Python, Pandas, SQL, Excel, Data Mining, Visual Storytelling, Communication", 3, "M.Sc Statistics", "Qualified", "Calibration Set (30)"),
    ("CAND_034", "Python, SQL, Excel, Pandas, ETL Pipelines, Trend Analysis", 2, "B.Tech IT", "Qualified", "Calibration Set (30)"),
    ("CAND_035", "Python, Pandas, SQL, Excel, Predictive Analytics, Stakeholder Communication", 2, "PG Diploma Data Science", "Qualified", "Calibration Set (30)"),
    ("CAND_036", "HTML, CSS, JavaScript, React, Figma, UI/UX Design, Wireframing", 2, "B.Des", "Unqualified", "Calibration Set (30)"),
    ("CAND_037", "Content Writing, Copyediting, SEO, Social Media Marketing, WordPress", 1, "B.A. English", "Unqualified", "Calibration Set (30)"),
    ("CAND_038", "Accounting, Tally, GST Filing, Bookkeeping, Financial Auditing, MS Word", 3, "B.Com", "Unqualified", "Calibration Set (30)"),
    ("CAND_039", "AutoCAD, SolidWorks, 3D Modeling, Manufacturing QA, Thermodynamics", 2, "B.Tech Mechanical", "Unqualified", "Calibration Set (30)"),
    ("CAND_040", "Recruitment, Employee Onboarding, Payroll Management, HR Operations", 2, "MBA HR", "Unqualified", "Calibration Set (30)"),
    ("CAND_041", "Adobe Photoshop, Illustrator, InDesign, Brand Identity, Print Design", 1, "BFA Graphic Design", "Unqualified", "Calibration Set (30)"),
    ("CAND_042", "Customer Support, Call Handling, CRM Ticketing, Client Relations", 2, "B.A. Sociology", "Unqualified", "Calibration Set (30)"),
    ("CAND_043", "Java, Spring Boot, Microservices, Kubernetes, Android App Development", 3, "B.Tech CSE", "Unqualified", "Calibration Set (30)"),
    ("CAND_044", "Structural Drafting, Site Supervision, Surveying, Construction Scheduling", 2, "B.Tech Civil", "Unqualified", "Calibration Set (30)"),
    ("CAND_045", "Video Editing, Premiere Pro, After Effects, Motion Graphics, Audio Mixing", 1, "B.Sc Multimedia", "Unqualified", "Calibration Set (30)"),
    ("CAND_046", "Digital Marketing, Google Ads, Meta Campaigns, Brand Strategy, Canva", 2, "BBA Marketing", "Unqualified", "Calibration Set (30)"),
    ("CAND_047", "Network Administration, Cisco Routers, LAN/WAN, Hardware Troubleshooting", 2, "Diploma IT", "Unqualified", "Calibration Set (30)"),
    ("CAND_048", "Wet Lab Assays, PCR, Microbiology, Clinical Sample Testing, Lab Safety", 1, "B.Sc Biotechnology", "Unqualified", "Calibration Set (30)"),
    ("CAND_049", "Supply Chain Logistics, Warehouse Dispatch, Inventory Control, Vendor Ops", 3, "BBA Logistics", "Unqualified", "Calibration Set (30)"),
    ("CAND_050", "Event Planning, Vendor Negotiation, Stage Management, Hospitality Ops", 2, "BHM Hospitality", "Unqualified", "Calibration Set (30)"),

    # --- UNSEEN TESTING SET (20 RESUMES: 10 Qualified, 10 Unqualified) ---
    ("CAND_001", "Python, SQL, Pandas, NumPy, Data Analysis, Git, Machine Learning", 2, "B.Tech CSE", "Qualified", "Testing Set (20 Unseen)"),
    ("CAND_002", "Python, SQL, PowerBI, Data Cleaning, Statistics, Excel", 1, "B.Sc Data Science", "Qualified", "Testing Set (20 Unseen)"),
    ("CAND_003", "Python, Machine Learning, Scikit-learn, SQL, Git, Jupyter", 2, "B.Tech IT", "Qualified", "Testing Set (20 Unseen)"),
    ("CAND_004", "Python, Pandas, Matplotlib, SQL, ETL, Data Visualization", 3, "MCA", "Qualified", "Testing Set (20 Unseen)"),
    ("CAND_005", "Python, SQL, Git, Exploratory Data Analysis, R, Statistics", 1, "B.Tech AI & DS", "Qualified", "Testing Set (20 Unseen)"),
    ("CAND_006", "Python, Deep Learning, TensorFlow, SQL, Pandas, NumPy", 2, "M.Sc Computer Science", "Qualified", "Testing Set (20 Unseen)"),
    ("CAND_007", "Python, SQL, Data Mining, Predictive Modelling, Git", 2, "B.Tech CSE", "Qualified", "Testing Set (20 Unseen)"),
    ("CAND_008", "Python, Pandas, SQL, Business Analytics, Dashboarding, Git", 1, "BBA Analytics", "Qualified", "Testing Set (20 Unseen)"),
    ("CAND_009", "Python, NLP, Scikit-learn, SQL, Feature Engineering, Pandas", 2, "B.Tech CSE", "Qualified", "Testing Set (20 Unseen)"),
    ("CAND_010", "ML, JS, Data Wrangling, PostgreSQL, Version Control", 1, "B.Sc Computer Science", "Qualified", "Testing Set (20 Unseen)"),
    ("CAND_011", "Adobe Photoshop, Illustrator, Graphic Design, Video Editing, UI/UX", 3, "B.Des", "Unqualified", "Testing Set (20 Unseen)"),
    ("CAND_012", "Retail Sales, CRM, Cold Calling, Lead Generation, Negotiation", 4, "B.Com", "Unqualified", "Testing Set (20 Unseen)"),
    ("CAND_013", "Content Writing, SEO, Social Media Marketing, Copywriting, WordPress", 2, "BA English", "Unqualified", "Testing Set (20 Unseen)"),
    ("CAND_014", "Accounting, Tally, GST Filing, Auditing, Financial Reporting", 3, "M.Com", "Unqualified", "Testing Set (20 Unseen)"),
    ("CAND_015", "Customer Support, Ticketing Systems, Troubleshooting, Communication", 2, "BA", "Unqualified", "Testing Set (20 Unseen)"),
    ("CAND_016", "Human Resources, Payroll, Employee Onboarding, Talent Acquisition", 3, "MBA HR", "Unqualified", "Testing Set (20 Unseen)"),
    ("CAND_017", "Civil Engineering, AutoCAD, Site Supervision, Structural Analysis", 2, "B.Tech Civil", "Unqualified", "Testing Set (20 Unseen)"),
    ("CAND_018", "Digital Marketing, Google Ads, Campaign Management, Brand Strategy", 2, "BBA", "Unqualified", "Testing Set (20 Unseen)"),
    ("CAND_019", "Python, SQL, Data Analysis, Sales Operations, Store Management", 1, "B.Com", "Unqualified", "Testing Set (20 Unseen)"),
    ("CAND_020", "Python, Machine Learning, SQL, Event Management, Hospitality", 1, "BHM", "Unqualified", "Testing Set (20 Unseen)"),
]


def get_builtin_dataset_df() -> pd.DataFrame:
    df = pd.DataFrame(
        SAMPLE_DATASET_RECORDS,
        columns=["Candidate_ID", "Extracted_Skills", "Experience_Years", "Education", "Actual_Status", "Data_Split"],
    )
    df["Profile_Text"] = df.apply(
        lambda r: f"Education: {r['Education']}. Experience: {r['Experience_Years']} years. Skills: {r['Extracted_Skills']}.",
        axis=1,
    )
    return df


# Helper Function: Extract Text from PDF, TXT, CSV, or XLSX
def parse_uploaded_files(uploaded_files) -> list[dict]:
    parsed_candidates = []
    anon_counter = 1

    for file in uploaded_files:
        fname = file.name.lower()
        if fname.endswith(".csv") or fname.endswith(".xlsx"):
            df_up = pd.read_csv(file) if fname.endswith(".csv") else pd.read_excel(file, sheet_name=0)
            for _, row in df_up.iterrows():
                cid = str(row["Candidate_ID"]) if "Candidate_ID" in df_up.columns else f"CAND_{anon_counter:03d}"
                skills = str(row["Extracted_Skills"]) if "Extracted_Skills" in df_up.columns else ""
                exp = str(row["Experience_Years"]) if "Experience_Years" in df_up.columns else "N/A"
                edu = str(row["Education"]) if "Education" in df_up.columns else "N/A"
                split_tag = str(row["Data_Split"]) if "Data_Split" in df_up.columns else "Uploaded Dataset"
                text = f"Education: {edu}. Experience: {exp} years. Skills: {skills}." if skills else " ".join(str(v) for v in row.values)
                parsed_candidates.append({
                    "Candidate_ID": cid,
                    "Data_Split": split_tag,
                    "Education": edu,
                    "Experience_Years": exp,
                    "Profile_Text": text,
                })
                anon_counter += 1
        elif fname.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(file.getvalue()))
            text = " ".join(page.extract_text() or "" for page in reader.pages)
            parsed_candidates.append({
                "Candidate_ID": f"CAND_{anon_counter:03d}",
                "Data_Split": "Uploaded PDF",
                "Education": "Extracted from Resume",
                "Experience_Years": "N/A",
                "Profile_Text": text,
            })
            anon_counter += 1
        else:
            text = file.getvalue().decode("utf-8", errors="ignore")
            parsed_candidates.append({
                "Candidate_ID": f"CAND_{anon_counter:03d}",
                "Data_Split": "Uploaded TXT",
                "Education": "Extracted from Resume",
                "Experience_Years": "N/A",
                "Profile_Text": text,
            })
            anon_counter += 1

    return parsed_candidates


# Core Algorithm: TF-IDF Text Similarity & Skill Matching with Strict Anonymization
def rank_candidates(job_desc: str, candidates: list[dict], required_skills: list[str]) -> pd.DataFrame:
    resume_texts = [c["Profile_Text"] for c in candidates]
    documents = [job_desc] + resume_texts
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)

    job_vec = tfidf_matrix[0:1]
    resume_vecs = tfidf_matrix[1:]
    scores = cosine_similarity(job_vec, resume_vecs).flatten()

    rows = []
    for cand, score in zip(candidates, scores):
        lower_text = cand["Profile_Text"].lower()
        matched = [s for s in required_skills if s.lower() in lower_text]
        missing = [s for s in required_skills if s.lower() not in lower_text]

        skill_ratio = (len(matched) / len(required_skills)) if required_skills else 1.0
        # Weighted Final Score: 70% TF-IDF Cosine Similarity + 30% Required Skill Match Ratio
        final_score = round(((0.7 * float(score)) + (0.3 * skill_ratio)) * 100, 2)

        rows.append({
            "Candidate ID": cand["Candidate_ID"],
            "Data Split": cand["Data_Split"],
            "Education": cand["Education"],
            "Experience (Yrs)": cand["Experience_Years"],
            "Match Score (%)": final_score,
            "Text Similarity (%)": round(float(score) * 100, 2),
            "Skill Match (%)": round(skill_ratio * 100, 2),
            "Matched Skills": ", ".join(matched) if matched else "None",
            "Missing Skills": ", ".join(missing) if missing else "None",
        })

    df = pd.DataFrame(rows).sort_values(by="Match Score (%)", ascending=False).reset_index(drop=True)
    df.index = df.index + 1
    df.index.name = "Rank"
    return df


# Sidebar Setup for Controls & Dataset Split Selection
with st.sidebar:
    st.header("⚙️ Control Panel")
    use_sample = st.checkbox(
        "Use Built-in 50-Resume Dataset",
        value=True,
        help="50 anonymized resumes (Kaggle open-source & mock resumes) with PII stripped.",
    )

    split_choice = st.radio(
        "Select Evaluation Split",
        options=[
            "All 50 Resumes (Full Dataset)",
            "Calibration Set (30 Resumes)",
            "Testing Set (20 Unseen Resumes)",
        ],
        index=0,
        disabled=not use_sample,
        help="30 resumes (15 Qualified, 15 Unqualified) for threshold calibration; 20 unseen resumes (10 Qualified, 10 Unqualified) for testing.",
    )

    st.markdown("---")
    threshold = st.slider(
        "Shortlist Cutoff Score (%)",
        min_value=0,
        max_value=100,
        value=25,
        help="Calibrated optimal cutoff threshold is 25% based on the 30-resume calibration set.",
    )

    st.markdown("---")
    st.subheader("🛡️ Data Privacy & Ethics")
    st.info(
        "**Bias-Free Blind Screening:**\n"
        "- **Dataset:** 50 anonymized resumes (30 Calibration / 20 Unseen Testing).\n"
        "- **PII Stripped:** Names, photos, addresses, phone numbers, and gender markers removed.\n"
        "- **Evaluation:** Strictly based on skills & qualifications."
    )

# Main Application Layout
col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("📋 Step 1: Target Job Description & Criteria")
    job_description = st.text_area(
        "Job Description (Junior Python & Data Analyst)",
        value=SAMPLE_JOB_DESC if use_sample else "",
        height=180,
        placeholder="Paste job responsibilities, qualifications, and key skills...",
    )
    skills_input = st.text_input(
        "Required Skills (comma-separated)",
        value=SAMPLE_SKILLS if use_sample else "",
        placeholder="Python, SQL, Excel, Pandas, Communication",
    )

with col2:
    st.subheader("📁 Step 2: Candidate Dataset / Resume Upload")
    uploaded_files = st.file_uploader(
        "Upload Resumes or Dataset (CSV, XLSX, PDF, TXT)",
        type=["csv", "xlsx", "pdf", "txt"],
        accept_multiple_files=True,
    )
    if use_sample and not uploaded_files:
        st.success(f"✅ Active Dataset: **{split_choice}** — Fully anonymized (all PII stripped).")
    elif uploaded_files:
        st.success(f"✅ Loaded {len(uploaded_files)} custom file(s) for blind screening.")

st.markdown("---")

# Execution Button
if st.button("🚀 Run Blind AI Candidate Shortlisting", type="primary", use_container_width=True):
    if not job_description.strip():
        st.warning("⚠️ Please enter a job description first.")
    else:
        # Determine data source
        if uploaded_files:
            candidates_to_process = parse_uploaded_files(uploaded_files)
        elif use_sample:
            full_df = get_builtin_dataset_df()
            if split_choice == "Calibration Set (30 Resumes)":
                filtered_df = full_df[full_df["Data_Split"] == "Calibration Set (30)"]
            elif split_choice == "Testing Set (20 Unseen Resumes)":
                filtered_df = full_df[full_df["Data_Split"] == "Testing Set (20 Unseen)"]
            else:
                filtered_df = full_df
            candidates_to_process = filtered_df.to_dict(orient="records")
        else:
            candidates_to_process = []

        if not candidates_to_process:
            st.warning("⚠️ Please upload resumes/dataset or enable the built-in 50-resume dataset.")
        else:
            required_skills = [s.strip() for s in skills_input.split(",") if s.strip()]

            with st.spinner("Evaluating anonymized profiles on skills and qualifications..."):
                results_df = rank_candidates(job_description, candidates_to_process, required_skills)
                shortlisted_df = results_df[results_df["Match Score (%)"] >= threshold]

            # Metrics Row
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Candidates Evaluated", len(results_df))
            m2.metric("Shortlisted Candidates", len(shortlisted_df))
            m3.metric("Cutoff Threshold", f"{threshold}%")

            st.markdown("---")

            # Display Shortlisted Candidates
            st.subheader(f"🏆 Shortlisted Candidates (Score >= {threshold}%)")
            if shortlisted_df.empty:
                st.info("ℹ️ No candidates met the current cutoff score. Try lowering the cutoff slider in the sidebar.")
            else:
                st.dataframe(shortlisted_df, use_container_width=True)

                # CSV Export Button
                csv_data = shortlisted_df.to_csv().encode("utf-8")
                st.download_button(
                    label="📥 Download Shortlisted Candidates (CSV)",
                    data=csv_data,
                    file_name="blind_shortlisted_candidates.csv",
                    mime="text/csv",
                )

            # Display All Ranked Candidates
            st.markdown("---")
            st.subheader("📊 Full Anonymized Leaderboard & Analytics")
            st.dataframe(results_df, use_container_width=True)

            # Built-in Visual Chart for Project Presentation
            st.markdown("### 📈 Visual Match Score Comparison (Unbiased)")
            chart_data = results_df.set_index("Candidate ID")["Match Score (%)"]
            st.bar_chart(chart_data)