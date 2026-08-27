# Retention Console

Streamlit prototype for an airline loyalty churn-retention playbook (IITG C&A Summer Projects 2026, P3).

Scores 12,170 active loyalty members at the July 2018 cutoff, ranks them by expected revenue loss, and turns the ranking into an outreach-call queue whose size responds to two live economics sliders (save rate, cost per call).

Run locally:

```
pip install -r requirements.txt
streamlit run app/retention_console.py
```

Data in `data/clean/` is derived from the Maven Analytics airline loyalty program dataset by the pipeline scripts in the parent project (steps 01-06).
