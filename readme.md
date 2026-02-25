# SkillGap 🧠
An interpretable resume–role alignment demo: predicts fit score and explains missing skills.

## Features
- Fit score (DistilBERT + Siamese diff head)
- Threshold calibration (default 0.75)
- SkillGap explainability: matched vs missing skills
- Streamlit UI demo

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py