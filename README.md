# Multi-Platform Social Media Engagement Prediction Platform

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-social-media-engagement-prediction-app-qyaozy.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: Production](https://img.shields.io/badge/Status-Production%20Live-brightgreen.svg)](https://sohailahmed-bsrh-social-media-engagement-prediction-app-qyaozy.streamlit.app/)

## Executive Overview
A predictive marketing analytics platform modeling audience engagement dynamics across Instagram, YouTube, Twitter/X, and LinkedIn.

🔗 **Live Public Application:** [https://sohailahmed-bsrh-social-media-engagement-prediction-app-qyaozy.streamlit.app/](https://sohailahmed-bsrh-social-media-engagement-prediction-app-qyaozy.streamlit.app/)

---

## Key Features & Analytics Capabilities
- **Multi-Platform**: Multi-Platform Dashboard comparing engagement velocity across social networks.
- **Sentiment**: Sentiment & Emotion Dynamics analyzing engagement correlation with emotional tones.
- **Live**: Live Engagement Score Predictor forecasting reach and likes from post parameters.
- **Model**: Model Diagnostics showcasing residual distributions, R-squared, and feature weights.
- **Content**: Content Strategy guidance recommending optimal posting windows and hashtag density.

---

## Dataset & Model Specifications

- **Dataset Description:** Social Media Engagement dataset (10,000 posts, 28 attributes capturing platform, timing, content categories, hashtags, and sentiment).
- **Model Architecture & Methodology:** Supervised Gradient Boosting and Random Forest regression models predicting expected impressions, shares, and engagement rates.
- **Interface & Framework:** Built with Python, Streamlit, Plotly Express, and Scikit-Learn / Ultralytics.

---

## Local Setup & Installation

To run this application locally on your workstation:

```bash
# 1. Clone repository
git clone https://github.com/sohailahmed-bsrh/social-media-engagement-prediction.git
cd social-media-engagement-prediction

# 2. Create and activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Streamlit application
streamlit run app.py
```

The application will launch in your browser at `http://localhost:8501`.

---

## Cloud Deployment

This repository is optimized for deployment on **Streamlit Community Cloud**:
- **Main file path:** `app.py`
- **Branch:** `main`
- **Python version:** 3.10+
- **Live Deployment URL:** [https://sohailahmed-bsrh-social-media-engagement-prediction-app-qyaozy.streamlit.app/](https://sohailahmed-bsrh-social-media-engagement-prediction-app-qyaozy.streamlit.app/)

---

## Author & Engineering Attribution

**Sohail Ahmed**  
AI & Data Science Engineer  
- **GitHub:** [@sohailahmed-bsrh](https://github.com/sohailahmed-bsrh)  
- **Portfolio:** [sohailahmed.devsil.com](https://sohailahmed.devsil.com)  
- **LinkedIn:** [sohail-ahmed-bsrh](https://linkedin.com/in/sohail-ahmed-bsrh)
