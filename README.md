# Social Media Engagement & Viral Content Reach Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-social-media-engagement-prediction-app-qyaozy.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Predictive%20Analytics-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: Production](https://img.shields.io/badge/Status-Production%20Live-brightgreen.svg)](https://sohailahmed-bsrh-social-media-engagement-prediction-app-qyaozy.streamlit.app/)

## Executive Overview
The **Social Media Engagement & Viral Content Predictor** is a machine learning pipeline that models and forecasts audience interaction rates (likes, shares, comments) across social marketing campaigns. Built for growth marketers, social media strategists, and brand managers, it identifies the optimal content format, caption length, hashtag count, and publishing schedule to maximize organic engagement.

> **Live Production Application:** [Launch Engagement Predictor](https://sohailahmed-bsrh-social-media-engagement-prediction-app-qyaozy.streamlit.app/)

---

## Architectural Workflow & Prediction Pipeline

```mermaid
flowchart LR
    A[Post Metadata & Visual Format] --> B[Feature Engineering & Text Length]
    B --> C[Ensemble Regression Model]
    C --> D[Engagement Tier & Viral Score]
    D --> E[Interactive Publishing Optimizer UI]
```

---

## Core Predictive Capabilities

1. **Pre-Publishing Engagement Estimator**:
   - Allows creators to simulate a draft post: Select post type (Video, Carousel, Single Image), caption character count, hashtag density, follower tier, and posting hour.
   - Outputs predicted engagement rate and assigns a Viral Score (0 - 100).

2. **Optimal Schedule Optimizer**:
   - Heatmap displaying expected audience availability and interaction velocity by hour of day and day of week.

---

## Feature Matrix & Post Parameters

| Variable | Type | Options / Range | Impact on Engagement |
|---|---|---|---|
| `Post_Type` | Categorical | Video, Carousel, Image | Video and carousel show +45% higher share rates |
| `Followers_Count` | Integer | 500 - 1,000,000 | Engagement rate normalizes inversely as scale grows |
| `Caption_Length` | Integer | 10 - 2,200 characters | Sweet spot identified between 120 - 250 characters |
| `Hashtags_Count` | Integer | 0 - 30 hashtags | Optimal range: 3 - 7 targeted niche hashtags |
| `Hour_of_Day` | Integer | 0 - 23 (24h) | Peak engagement windows: 12:00 - 14:00 & 19:00 - 21:00 |

---

## Model Benchmark & Validation

| Model | R² Score | RMSE (Engagement %) | MAE | Accuracy on Viral Class |
|---|---|---|---|---|
| **Random Forest Regressor** | **0.841** | **0.82%** | **0.58%** | **87.2%** |
| Gradient Boosting (XGBoost) | 0.835 | 0.85% | 0.61% | 86.5% |
| Ridge Regression (L2) | 0.742 | 1.12% | 0.84% | 78.1% |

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
  <img src="https://avatars.githubusercontent.com/u/359389843?v=4" width="120" height="120" style="border-radius: 50%; border: 3px solid #4F46E5; box-shadow: 0 4px 14px rgba(0,0,0,0.25);" alt="Sohail Ahmed"/>
  <br/>
  <h3>Sohail Ahmed</h3>
  <p><b>AI Engineer | Machine Learning Specialist | Full-Stack AI Developer</b></p>
  <p><i>Building enterprise machine learning pipelines, predictive healthcare systems, and scalable full-stack AI applications.</i></p>

  <p>
    <a href="https://github.com/sohailahmed-bsrh" target="_blank">
      <img src="https://img.shields.io/badge/GitHub-sohailahmed--bsrh-181717?style=for-the-badge&logo=github" alt="GitHub"/>
    </a>
    <a href="https://sohailahmed-bsrh.github.io/myportfolio/" target="_blank">
      <img src="https://img.shields.io/badge/Portfolio-Live%20Website-FF4B4B?style=for-the-badge&logo=streamlit" alt="Portfolio"/>
    </a>
    <a href="https://linkedin.com" target="_blank">
      <img src="https://img.shields.io/badge/LinkedIn-Sohail%20Ahmed-0A66C2?style=for-the-badge&logo=linkedin" alt="LinkedIn"/>
    </a>
    <a href="https://kaggle.com" target="_blank">
      <img src="https://img.shields.io/badge/Kaggle-sohailahmed-20BEFF?style=for-the-badge&logo=kaggle" alt="Kaggle"/>
    </a>
    <a href="mailto:bsrh.tech@gmail.com">
      <img src="https://img.shields.io/badge/Email-bsrh.tech%40gmail.com-EA4335?style=for-the-badge&logo=gmail" alt="Email"/>
    </a>
    <a href="https://wa.me/923295619719" target="_blank">
      <img src="https://img.shields.io/badge/WhatsApp-%2B92%20329%205619719-25D366?style=for-the-badge&logo=whatsapp" alt="WhatsApp"/>
    </a>
  </p>
</div>

---

### License
This project is open-source under the [MIT License](LICENSE). Built for academic, industrial research, and clinical analytics benchmarks.
