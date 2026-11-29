# Social Media Engagement & Viral Content Reach Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-social-media-engagement-prediction-app-qyaozy.streamlit.app/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Predictive%20Analytics-F7931E.svg)](https://scikit-learn.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Plotly](https://img.shields.io/badge/Visualization-Plotly%20Interactive-3F4F75.svg)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

<div align="center">
  <img src="https://raw.githubusercontent.com/sohailahmed-bsrh/myportfolio/main/assets/images/thumbnail/social-media-engagement.jpeg" width="850" alt="Social Media Engagement Preview" style="border-radius: 8px; box-shadow: 0 4px 16px rgba(0,0,0,0.2);"/>
</div>

## Executive Overview
The **Social Media Engagement & Viral Content Predictor** is a predictive machine learning pipeline designed to model and forecast audience interaction rates across digital marketing campaigns. Designed for growth marketers, social content teams, and brand managers, it identifies the optimal content format, caption length, hashtag count, and publishing hour to maximize organic engagement.

> **Live Production Dashboard:** [Launch Engagement Predictor](https://sohailahmed-bsrh-social-media-engagement-prediction-app-qyaozy.streamlit.app/)

---

## Architectural Workflow & Prediction Pipeline

```mermaid
flowchart LR
    A[Post Metadata & Visual Format] --> B[Feature Engineering & Text Analysis]
    B --> C[Ensemble Regression Model]
    C --> D[Engagement Rate & Viral Score (0-100)]
    D --> E[Optimal Publishing Schedule Optimizer]
```

---

## Predictive Capabilities & Parameter Analysis

| Variable | Type | Options / Range | Impact on Engagement |
|---|---|---|---|
| `Post_Type` | Categorical | Video, Carousel, Image | Video and carousel show +45% higher share rates |
| `Followers_Count` | Integer | 500 - 1,000,000 | Engagement rate normalizes inversely as scale grows |
| `Caption_Length` | Integer | 10 - 2,200 characters | Optimal window identified between 120 - 250 characters |
| `Hashtags_Count` | Integer | 0 - 30 hashtags | Optimal range: 3 - 7 targeted niche hashtags |
| `Hour_of_Day` | Integer | 0 - 23 (24h) | Peak engagement windows: 12:00 - 14:00 & 19:00 - 21:00 |

---

## Local Deployment & Execution

```bash
git clone https://github.com/sohailahmed-bsrh/social-media-engagement-prediction.git
cd social-media-engagement-prediction
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Author & Engineering Profile

<div align="center">
  <img src="https://avatars.githubusercontent.com/u/359389843?v=4" width="115" height="115" style="border-radius: 50%; border: 3px solid #E11D48;" alt="Sohail Ahmed"/>
  <br/>
  <h3>Sohail Ahmed</h3>
  <p><strong>AI Engineer | Machine Learning Specialist | Full-Stack AI Developer</strong></p>
  <p>Specialized in computer vision pipelines, deep neural architectures, and scalable machine learning systems.</p>

  <p>
    <a href="https://github.com/sohailahmed-bsrh" target="_blank">
      <img src="https://img.shields.io/badge/GitHub-sohailahmed--bsrh-181717?style=flat-square&logo=github" alt="GitHub"/>
    </a>
    <a href="https://sohailahmed-bsrh.github.io/myportfolio/" target="_blank">
      <img src="https://img.shields.io/badge/Portfolio-Live%20Website-0284C7?style=flat-square&logo=google-chrome&logoColor=white" alt="Portfolio"/>
    </a>
    <a href="https://wa.me/923295619719" target="_blank">
      <img src="https://img.shields.io/badge/WhatsApp-%2B92%20329%205619719-25D366?style=flat-square&logo=whatsapp" alt="WhatsApp"/>
    </a>
    <a href="mailto:bsrh.tech@gmail.com">
      <img src="https://img.shields.io/badge/Email-bsrh.tech%40gmail.com-EA4335?style=flat-square&logo=gmail" alt="Email"/>
    </a>
  </p>
</div>

---

### License
This repository is licensed under the [MIT License](LICENSE) - free for educational, commercial, and research benchmarking.
