import streamlit as st
import PyPDF2
import uuid
import requests
import json
import re
import unicodedata
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct
from openai import OpenAI

# --- Configuration ---
QDRANT_URL = "https://qdrant-az-dev.smartx.services"
QDRANT_API_KEY = "smartx-dev"
COLLECTION_NAME = "my_collection"
OPENAI_API_KEY = "openapi"

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60.0)
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# --- Clean Text ---
def clean_text(text):
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")

# --- Extract text from PDF ---
def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ''
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return clean_text(text)

# --- Fetch Uploaded JDs ---
def fetch_uploaded_jds_http(limit=50):
    url = f"{QDRANT_URL}/collections/{COLLECTION_NAME}/points/scroll"
    headers = {
        "Content-Type": "application/json",
        "api-key": QDRANT_API_KEY
    }
    payload = {
        "with_payload": True,
        "with_vector": False,
        "limit": limit
    }

    try:
        response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=30)
        if response.status_code == 200:
            return response.json().get("result", {}).get("points", [])
        else:
            st.error(f"❌ Failed to fetch JDs: {response.status_code}")
            return []
    except requests.exceptions.RequestException as e:
        st.error(f"❌ Request error: {str(e)}")
        return []

# --- GPT Similarity Score ---
def get_similarity_score(resume_text, jd_text):
    try:
        prompt = f"""
You are an expert recruiter.

1. Compare the following resume and job description.
2. Give a similarity score as a percentage between 0 and 100.
3. Then, explain briefly (in 2-3 lines) why this score was given.
4. Respond in the following format only:

Score: <number>%
Reason: <short explanation>

Resume:
\"\"\"{resume_text[:3000]}\"\"\"

Job Description:
\"\"\"{jd_text[:3000]}\"\"\"
"""
        response = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        content = response.choices[0].message.content.strip()

        score_match = re.search(r"Score:\s*(\d+(\.\d+)?)%", content)
        reason_match = re.search(r"Reason:\s*(.*)", content, re.DOTALL)

        score = float(score_match.group(1)) if score_match else 0.0
        reason = reason_match.group(1).strip() if reason_match else "No explanation provided."
        return score, reason

    except Exception as e:
        st.error(f"❌ GPT error: {str(e)}")
        return 0.0, "Error during score generation"

# --- Streamlit UI ---
st.set_page_config(page_title="TalentAlign AI", layout="wide")
st.title("💼 TalentAlign AI — Resume Matcher (GPT-Based)")

tab1, tab2, tab3 = st.tabs(["🧾 Resume Matching", "📚 View JDs", "📄 Upload JD"])

# --- Tab 1: Resume Matching ---
with tab1:
    st.header("🧾 Upload Resume to Match Top JDs")
    resume_file = st.file_uploader("Upload your resume (PDF)", type="pdf")
    top_k = st.slider("🔍 Number of top matches", 1, 20, 5)

    if resume_file:
        resume_text = extract_text_from_pdf(resume_file)
        st.success("✅ Resume uploaded and text extracted.")

        with st.spinner("🔍 Matching with uploaded job descriptions..."):
            all_jds = fetch_uploaded_jds_http(limit=50)
            scored_matches = []

            for jd in all_jds:
                payload = jd.get("payload", {})
                jd_text = payload.get("text", "")
                jd_name = payload.get("name", "Unnamed JD")

                if jd_text.strip():
                    score, reason = get_similarity_score(resume_text, jd_text)
                    scored_matches.append((score, jd_name, jd_text, reason))

            scored_matches.sort(reverse=True, key=lambda x: x[0])
            top_matches = scored_matches[:top_k]

            st.subheader("🎯 Top Matched Job Descriptions")
            for score, name, text, reason in top_matches:
                with st.expander(f"✅ {name} — Score: {score:.1f}%"):
                    st.markdown(f"**🔍 Why it matches:** {reason}")
                    st.write(text[:1000] + ("..." if len(text) > 1000 else ""))

# --- Tab 2: View All JDs ---
with tab2:
    st.header("📚 View All Uploaded Job Descriptions")
    view_limit = st.slider("🔢 Number of JDs to display", 1, 100, 10, key="view_slider")

    with st.spinner("🔍 Fetching from Qdrant..."):
        all_points = fetch_uploaded_jds_http(view_limit)

    if all_points:
        for i, pt in enumerate(all_points, 1):
            name = pt.get("payload", {}).get("name", f"JD {i}")
            text = pt.get("payload", {}).get("text", "")
            if text.strip():
                with st.expander(f"📄 {name}"):
                    st.write(text[:1000] + ("..." if len(text) > 1000 else ""))
            else:
                with st.expander(f"📄 {name}"):
                    st.write(text[:1000] + (f"There is no readable content "))

            
    else:
        st.info("ℹ️ No job descriptions found.")

# --- Tab 3: Upload JD ---
with tab3:
    st.header("📄 Upload a Job Description")
    jd_file = st.file_uploader("Upload JD (PDF only)", type=["pdf"], key="upload_jd")

    if jd_file:
        jd_text = extract_text_from_pdf(jd_file)
        if jd_text.strip():
            with st.spinner("📤 Uploading JD to Qdrant..."):
                try:
                    point = PointStruct(
                        id=str(uuid.uuid4()),
                        vector=[0.0],
                        payload={"text": jd_text, "name": jd_file.name}
                    )
                    client.upsert(collection_name=COLLECTION_NAME, points=[point])
                    st.success(f"✅ JD `{jd_file.name}` uploaded successfully.")
                except Exception as e:
                    st.error(f"❌ Upload error: {str(e)}")
        else:
            st.warning("⚠️ This PDF has no readable content.")
