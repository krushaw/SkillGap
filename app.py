from pathlib import Path
import ast
import re
import pandas as pd
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

# ---------------------------
# Page config + styling
# ---------------------------
st.set_page_config(
    page_title="SkillGap",
    page_icon="🧠",
    layout="wide"
)

CUSTOM_CSS = """
<style>
/* general */
.block-container {padding-top: 2rem; padding-bottom: 2rem;}
h1, h2, h3 {letter-spacing: -0.3px;}
.small-muted {color: #9aa0a6; font-size: 0.9rem;}
.card {
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 18px;
  padding: 18px;
  background: rgba(255,255,255,0.03);
}
.badge {
  display: inline-block;
  padding: 6px 10px;
  margin: 4px 6px 0 0;
  border-radius: 999px;
  font-size: 0.85rem;
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(255,255,255,0.04);
}
.badge.good {border-color: rgba(46, 204, 113, 0.35);}
.badge.bad  {border-color: rgba(231, 76, 60, 0.35);}
.kpi {
  border-radius: 18px;
  padding: 14px 16px;
  border: 1px solid rgba(255,255,255,0.08);
  background: rgba(255,255,255,0.03);
}
.kpi .label {font-size: 0.9rem; color: #9aa0a6;}
.kpi .value {font-size: 1.8rem; font-weight: 700; margin-top: 6px;}
hr {border: none; border-top: 1px solid rgba(255,255,255,0.08); margin: 16px 0;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------
# Helpers (same logic as notebook)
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

    # sort missing by score ascending (most missing first)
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
    def __init__(self, model_name="distilbert-base-uncased"):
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
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = SkillGapModel().to(device)

    # load weights
    MODEL_PATH = r"C:\Users\kruta\OneDrive\Documents\AI Resume Project\skillgap_model.pt"
    base = Path(__file__).parent
    state = torch.load(base / "skillgap_model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, tokenizer, device

@st.cache_data
def load_data():
    base = Path(__file__).parent  # folder where app.py lives
    cand = pd.read_csv(base / "candidates.csv")
    jobs = pd.read_csv(base / "jobs.csv")
    return cand, jobs

def predict_proba(model, tokenizer, device, candidate_text, job_text, max_len=256):
    with torch.no_grad():
        c = tokenizer(candidate_text, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
        j = tokenizer(job_text, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")

        logits = model(
            c["input_ids"].to(device),
            c["attention_mask"].to(device),
            j["input_ids"].to(device),
            j["attention_mask"].to(device),
        )
        prob = torch.sigmoid(logits).cpu().item()
        return float(prob)

# ---------------------------
# UI
# ---------------------------
st.title("SkillGap 🧠")
st.markdown('<div class="small-muted">Interpretable resume–role alignment: fit score + missing skills.</div>', unsafe_allow_html=True)

model, tokenizer, device = load_model()
candidate_df, job_df = load_data()

THRESHOLD = 0.75

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Candidate")
    mode_c = st.radio("Input type", ["Pick from dataset", "Paste text"], horizontal=True, key="cand_mode")

    if mode_c == "Pick from dataset":
        role = st.selectbox("Role", sorted(candidate_df["Role"].unique()))
        subset = candidate_df[candidate_df["Role"] == role].reset_index(drop=True)
        idx = st.slider("Example", 0, max(0, len(subset)-1), 0)
        candidate_text = subset.loc[idx, "text"]
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write(candidate_text)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        candidate_text = st.text_area("Paste candidate profile / resume text", height=240, placeholder="Paste here...")

with right:
    st.subheader("Job")
    mode_j = st.radio("Input type", ["Pick from dataset", "Paste text"], horizontal=True, key="job_mode")

    if mode_j == "Pick from dataset":
        cat = st.selectbox("Category", sorted(job_df["category"].unique()))
        jsub = job_df[job_df["category"] == cat].reset_index(drop=True)
        jidx = st.slider("Job example", 0, max(0, len(jsub)-1), 0)
        job_title = jsub.loc[jidx, "job_title"]
        job_desc = jsub.loc[jidx, "job_description"]
        job_text = f"{job_title}\n{job_desc}"

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f"**{job_title}**")
        st.write(job_desc)
        st.markdown('</div>', unsafe_allow_html=True)

        job_skills_raw = jsub.loc[jidx, "job_skill_set"]
        job_skills = ast.literal_eval(job_skills_raw)
    else:
        job_title = st.text_input("Job title (optional)", "")
        job_desc = st.text_area("Paste job description", height=240, placeholder="Paste here...")
        job_text = f"{job_title}\n{job_desc}".strip()

        st.caption("For pasted jobs, add skills as comma-separated values (optional but recommended).")
        skills_csv = st.text_input("Job skills (comma-separated)", "")
        job_skills = [s.strip() for s in skills_csv.split(",") if s.strip()]

st.markdown("---")

run = st.button("Analyze SkillGap", type="primary", use_container_width=True)

if run:
    if not candidate_text or not job_text:
        st.error("Please provide both candidate text and job text.")
        st.stop()

    prob = predict_proba(model, tokenizer, device, candidate_text, job_text)
    pred = "Match ✅" if prob >= THRESHOLD else "Not a match ❌"

    exp = explain_pair(candidate_text, job_skills) if len(job_skills) > 0 else None

    k1, k2, k3 = st.columns(3, gap="large")
    with k1:
        st.markdown('<div class="kpi"><div class="label">Fit score</div>'
                    f'<div class="value">{prob:.2f}</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown('<div class="kpi"><div class="label">Decision</div>'
                    f'<div class="value">{pred}</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown('<div class="kpi"><div class="label">Threshold</div>'
                    f'<div class="value">{THRESHOLD:.2f}</div></div>', unsafe_allow_html=True)

    if exp is None:
        st.info("No job skills provided → only fit score shown. Add job skills for SkillGap explanation.")
    else:
        # --- nicer SkillGap breakdown UI ---
        st.markdown("## SkillGap Breakdown")

        tab1, tab2, tab3 = st.tabs(["Summary", "Skills", "Details"])

        with tab1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("## SkillGap Summary")
            st.write(f"Coverage: **{exp['coverage']:.2f}** | Gap: **{exp['gap']:.2f}**")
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
                st.markdown('</div>', unsafe_allow_html=True)

        with tab3:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("### Details")
            st.write("Top missing skills:", exp["missing"][:10])
            st.write("Top matched skills:", exp["matched"][:10])
            st.markdown('</div>', unsafe_allow_html=True)





    st.markdown("---")
    st.caption("Note: SkillGap provides decision support. It should not be used as the sole basis for hiring decisions.")
