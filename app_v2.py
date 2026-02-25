from pathlib import Path
import ast
import re
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

# ---------------------------
# Config
# ---------------------------
APP_TITLE = "SkillGap"
THRESHOLD = 0.75
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 256

st.set_page_config(page_title=APP_TITLE, page_icon="🧠", layout="wide")

CUSTOM_CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1200px;}
h1, h2, h3 {letter-spacing: -0.4px;}
.small-muted {color: #9aa0a6; font-size: 0.95rem; margin-top: -8px;}
.divider {height: 1px; background: rgba(255,255,255,0.08); margin: 16px 0;}
.card {
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 18px;
  padding: 18px;
  background: rgba(255,255,255,0.03);
}
.kpi {
  border-radius: 18px;
  padding: 16px 16px;
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(255,255,255,0.03);
}
.kpi .label {font-size: 0.9rem; color: #9aa0a6;}
.kpi .value {font-size: 2.0rem; font-weight: 800; margin-top: 6px;}
.pill {
  display:inline-block; padding: 7px 12px; border-radius: 999px;
  border: 1px solid rgba(255,255,255,0.12); background: rgba(255,255,255,0.04);
  font-size: 0.9rem;
}
.pill.good {border-color: rgba(46, 204, 113, 0.35);}
.pill.bad  {border-color: rgba(231, 76, 60, 0.35);}
.badge {
  display:inline-block; padding: 6px 10px; margin: 6px 8px 0 0;
  border-radius: 999px; font-size: 0.86rem; white-space: nowrap;
  border: 1px solid rgba(255,255,255,0.12); background: rgba(255,255,255,0.04);
}
.badge.good {border-color: rgba(46, 204, 113, 0.35);}
.badge.bad  {border-color: rgba(231, 76, 60, 0.35);}
pre {white-space: pre-wrap;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------
# Helpers
# ---------------------------
def norm_skill(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s\+\#\-\.]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def tokenize_profile(text: str):
    text = text.lower()
    tokens = re.findall(r"[a-z0-9\+\#\.]+", text)
    return set(tokens)

def explain_pair(candidate_text, job_skills_list):
    cand_tokens = tokenize_profile(candidate_text)
    job_skills_norm = [norm_skill(s) for s in job_skills_list]

    matched, missing = [], []
    scores = {}

    for sk in job_skills_norm:
        parts = sk.split()
        hits = sum(1 for p in parts if p in cand_tokens)
        score = hits / max(len(parts), 1)
        scores[sk] = score
        if score >= 0.5:
            matched.append(sk)
        else:
            missing.append(sk)

    coverage = sum(scores.values()) / max(len(job_skills_norm), 1)
    gap = 1 - coverage

    missing_sorted = sorted(missing, key=lambda s: scores.get(s, 0.0))
    matched_sorted = sorted(matched, key=lambda s: scores.get(s, 0.0), reverse=True)

    return {
        "coverage": float(coverage),
        "gap": float(gap),
        "matched": matched_sorted,
        "missing": missing_sorted,
        "scores": scores
    }

# ---------------------------
# Model
# ---------------------------
class SkillGapModel(nn.Module):
    def __init__(self, model_name=MODEL_NAME):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, 1)

    def encode(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0]  # CLS

    def forward(self, cand_ids, cand_attn, job_ids, job_attn):
        cand_emb = self.encode(cand_ids, cand_attn)
        job_emb = self.encode(job_ids, job_attn)
        diff = torch.abs(cand_emb - job_emb)
        logits = self.classifier(diff).squeeze(1)
        return logits

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = SkillGapModel().to(device)

    base = Path(__file__).parent
    state = torch.load(base / "skillgap_model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, tokenizer, device

@st.cache_data
def load_data():
    base = Path(__file__).parent
    cand = pd.read_csv(base / "candidates.csv")
    jobs = pd.read_csv(base / "jobs.csv")
    return cand, jobs

def predict_proba(model, tokenizer, device, candidate_text, job_text):
    with torch.no_grad():
        c = tokenizer(candidate_text, truncation=True, padding="max_length",
                      max_length=MAX_LEN, return_tensors="pt")
        j = tokenizer(job_text, truncation=True, padding="max_length",
                      max_length=MAX_LEN, return_tensors="pt")

        logits = model(
            c["input_ids"].to(device),
            c["attention_mask"].to(device),
            j["input_ids"].to(device),
            j["attention_mask"].to(device),
        )
        return float(torch.sigmoid(logits).cpu().item())

# ---------------------------
# App
# ---------------------------
model, tokenizer, device = load_model()
candidate_df, job_df = load_data()

# Hero
st.markdown(f"# {APP_TITLE} 🧠")
st.markdown('<div class="small-muted">Interpretable resume–role alignment: fit score + missing skills.</div>',
            unsafe_allow_html=True)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# Sidebar inputs (cleaner layout)
st.sidebar.header("Inputs")
cand_mode = st.sidebar.radio("Candidate input", ["Pick from dataset", "Paste text"], index=0)
job_mode = st.sidebar.radio("Job input", ["Pick from dataset", "Paste text"], index=0)
st.sidebar.markdown("---")

# Candidate
if cand_mode == "Pick from dataset":
    role = st.sidebar.selectbox("Candidate role", sorted(candidate_df["Role"].unique()))
    subset = candidate_df[candidate_df["Role"] == role].reset_index(drop=True)
    idx = st.sidebar.slider("Candidate example", 0, max(0, len(subset) - 1), 0)
    candidate_text = subset.loc[idx, "text"]
else:
    candidate_text = st.sidebar.text_area("Paste candidate text", height=220)

# Job
job_skills = []
if job_mode == "Pick from dataset":
    cat = st.sidebar.selectbox("Job category", sorted(job_df["category"].unique()))
    jsub = job_df[job_df["category"] == cat].reset_index(drop=True)
    jidx = st.sidebar.slider("Job example", 0, max(0, len(jsub) - 1), 0)
    job_title = jsub.loc[jidx, "job_title"]
    job_desc = jsub.loc[jidx, "job_description"]
    job_text = f"{job_title}\n{job_desc}"

    job_skills_raw = jsub.loc[jidx, "job_skill_set"]
    try:
        job_skills = ast.literal_eval(job_skills_raw)
    except Exception:
        job_skills = []
else:
    job_title = st.sidebar.text_input("Job title (optional)", "")
    job_desc = st.sidebar.text_area("Paste job description", height=220)
    job_text = f"{job_title}\n{job_desc}".strip()

    skills_csv = st.sidebar.text_input("Job skills (comma-separated)", "")
    job_skills = [s.strip() for s in skills_csv.split(",") if s.strip()]

run = st.sidebar.button("Analyze", type="primary", use_container_width=True)

# Main panels
colA, colB = st.columns([1, 1], gap="large")

with colA:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Candidate")
    if candidate_text:
        st.write(candidate_text)
    else:
        st.caption("Provide candidate text to analyze.")
    st.markdown('</div>', unsafe_allow_html=True)

with colB:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Job")
    if job_mode == "Pick from dataset":
        st.markdown(f"**{job_title}**")
        st.write(job_desc)
    else:
        st.markdown(f"**{job_title or 'Job description'}**")
        st.write(job_desc)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

if run:
    if not candidate_text or not job_text:
        st.error("Please provide both candidate text and job text.")
        st.stop()

    prob = predict_proba(model, tokenizer, device, candidate_text, job_text)
    decision = prob >= THRESHOLD

    pill = f'<span class="pill {"good" if decision else "bad"}">' \
           f'{"Match ✅" if decision else "Needs upskilling ⚠️"}' \
           f'</span>'

    k1, k2, k3, k4 = st.columns([1, 1, 1, 1], gap="large")
    with k1:
        st.markdown(f'<div class="kpi"><div class="label">Fit score</div>'
                    f'<div class="value">{prob:.2f}</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="kpi"><div class="label">Decision</div>'
                    f'<div class="value">{pill}</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="kpi"><div class="label">Threshold</div>'
                    f'<div class="value">{THRESHOLD:.2f}</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="kpi"><div class="label">Confidence</div>'
                    f'<div class="value">{abs(prob-0.5)*2:.2f}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    st.progress(min(max(prob, 0.0), 1.0))

    if len(job_skills) == 0:
        st.info("Add job skills to unlock the SkillGap explanation.")
        st.stop()

    exp = explain_pair(candidate_text, job_skills)

    tab1, tab2, tab3 = st.tabs(["Summary", "Skills", "Details"])

    with tab1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### SkillGap Summary")
        st.write(
            f"Coverage: **{exp['coverage']:.2f}** | Gap: **{exp['gap']:.2f}**"
        )
        st.progress(min(max(exp["coverage"], 0.0), 1.0))
        st.caption("Coverage is computed from partial skill phrase matching.")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab2:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("### Matched skills")
            if len(exp["matched"]) == 0:
                st.caption("No clear matches found.")
            else:
                chips = "".join([f'<span class="badge good">{s}</span>' for s in exp["matched"][:40]])
                st.markdown(chips, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("### Missing skills")
            if len(exp["missing"]) == 0:
                st.caption("No major gaps detected.")
            else:
                chips = "".join([f'<span class="badge bad">{s}</span>' for s in exp["missing"][:40]])
                st.markdown(chips, unsafe_allow_html=True)

                # Copy button (nice for demos)
                missing_text = ", ".join(exp["missing"][:25])
                st.download_button(
                    "Copy missing skills (text file)",
                    data=missing_text,
                    file_name="missing_skills.txt",
                    use_container_width=True
                )
            st.markdown('</div>', unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Debug / Details")
        st.write("This tab is useful for explaining your approach in interviews.")
        st.write("Top missing skills (first 10):", exp["missing"][:10])
        st.write("Top matched skills (first 10):", exp["matched"][:10])
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.caption("Note: SkillGap provides decision support and should not be the sole basis for hiring decisions.")
else:
    st.info("Pick a candidate + job from the sidebar, then click **Analyze**.")