# SkillGap — AI Resume-to-Job Alignment System

An explainable AI system that evaluates how well a candidate’s profile matches a job role and identifies critical skill gaps.

Built using transformer embeddings, interpretable scoring, and an interactive web interface for real-time analysis.

---

URL: https://skillgp.streamlit.app/

---
## Features

- Transformer-based matching using DistilBERT to predict resume–job alignment probability
- Explainable AI insights that quantify skill coverage and highlight missing skills
- SkillGap breakdown measuring candidate readiness using coverage and gap metrics
- Interactive Streamlit web application for real-time candidate vs job comparison
- End-to-end machine learning pipeline from preprocessing to deployment

---

## Model Architecture

- Encoder: DistilBERT embeddings  
- Comparison: Absolute difference between candidate and job embeddings  
- Classifier: Linear prediction head  
- Output: Match probability via sigmoid activation  

---

## Evaluation

- Accuracy: ~93%
- F1 score: ~0.91
- Decision threshold optimization performed
- Confusion matrix and classification metrics evaluated

---

## Explainability Method

For each job skill:

1. Normalize skill phrase  
2. Match tokens against candidate profile  
3. Compute partial match score  
4. Aggregate into coverage metric  

Outputs:

- Skill coverage
- Skill gap
- Matched skills
- Missing critical skills

---

## Running the Application Locally

### Install dependencies
pip install -r requirements.txt

### Run the Streamlit app
streamlit run app.py

---

## Project Structure

SkillGap/
│
├── app.py  
├── skillgap_model.pt  
├── candidates.csv  
├── jobs.csv  
├── skillgap_pairs.csv  
└── README.md  

---

## Technology Stack

- Python  
- PyTorch  
- HuggingFace Transformers  
- Streamlit  
- Pandas  
- NumPy  

---

## Use Cases

- Resume screening support  
- Candidate upskilling guidance  
- Hiring decision transparency  
- Career planning insights  

---

## Disclaimer

This system provides decision support only and should not be used as the sole basis for hiring decisions.

---

## Author

Krutarth Shah  
Computer Science, McMaster University  
Artificial Intelligence and Software Development

---

## Future Improvements

- Multi-job ranking and recommendations  
- Automated resume parsing  
- Semantic skill ontology integration  
- Industry-specific fine-tuning  
- Cloud deployment and public demo
