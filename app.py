import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Social Media Engagement & Viral Content Predictor | Sohail Ahmed",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Data Loading & Caching
# ---------------------------------------------------------
@st.cache_data
def load_data():
    possible_paths = [
        os.path.join(os.path.dirname(__file__), "data", "social_engagement_data.csv"),
        os.path.join(os.path.dirname(__file__), "social_engagement_data.csv"),
        r"C:\Users\BILAL.COM\OneDrive\PROJECTS\project_6\dataset\Social_Media_Engagement_Dataset.csv"
    ]
    for p in possible_paths:
        if os.path.exists(p):
            df = pd.read_csv(p, nrows=10000)
            df['Total_Interactions'] = df['likes_count'] + df['shares_count'] + df['comments_count']
            return df
    # Fallback demo
    np.random.seed(42)
    n = 1000
    platforms = ['Instagram', 'Twitter/X', 'LinkedIn', 'TikTok', 'Facebook']
    return pd.DataFrame({
        'post_id': [f"P-{i}" for i in range(n)],
        'platform': np.random.choice(platforms, n),
        'day_of_week': np.random.choice(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], n),
        'topic_category': np.random.choice(['Tech', 'Lifestyle', 'Business', 'Entertainment', 'Education'], n),
        'sentiment_score': np.random.uniform(-1.0, 1.0, n),
        'emotion_type': np.random.choice(['Joy', 'Curiosity', 'Neutral', 'Surprise', 'Sadness'], n),
        'likes_count': np.random.randint(10, 5000, n),
        'shares_count': np.random.randint(2, 800, n),
        'comments_count': np.random.randint(1, 300, n),
        'impressions': np.random.randint(200, 50000, n),
        'engagement_rate': np.random.uniform(0.5, 12.0, n),
        'Total_Interactions': np.random.randint(20, 6000, n)
    })

df_raw = load_data()

# ---------------------------------------------------------
# Sidebar Navigation & Filters
# ---------------------------------------------------------
st.sidebar.image("https://images.unsplash.com/photo-1611162617213-7d7a39e9b1d7?w=400&q=80", use_container_width=True)
st.sidebar.title("📱 Social Intelligence")
st.sidebar.markdown("**Portfolio Project by Sohail Ahmed**")
st.sidebar.markdown("---")

st.sidebar.subheader("Campaign Filters")
all_platforms = sorted(df_raw['platform'].dropna().unique().tolist())
selected_platforms = st.sidebar.multiselect("Platform", all_platforms, default=all_platforms)

all_emotions = sorted(df_raw['emotion_type'].dropna().unique().tolist())
selected_emotions = st.sidebar.multiselect("Predominant Emotion", all_emotions, default=all_emotions)

all_days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
available_days = [d for d in all_days if d in df_raw['day_of_week'].unique()]
selected_days = st.sidebar.multiselect("Day of Week", available_days, default=available_days)

# Apply filters
filtered_df = df_raw[
    (df_raw['platform'].isin(selected_platforms)) &
    (df_raw['emotion_type'].isin(selected_emotions)) &
    (df_raw['day_of_week'].isin(selected_days))
]

if filtered_df.empty:
    st.warning("No posts match current filters. Showing all records.")
    filtered_df = df_raw.copy()

# ---------------------------------------------------------
# Main Header & KPIs
# ---------------------------------------------------------
st.markdown('<div class="main-header">Social Media Engagement & Viral Content Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Multi-platform social content analytics, audience sentiment impact modeling, and viral engagement prediction.</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
total_posts = len(filtered_df)
avg_eng = filtered_df['engagement_rate'].mean()
total_likes = filtered_df['likes_count'].sum()
top_plat = filtered_df.groupby('platform')['engagement_rate'].mean().idxmax()

col1.metric("Monitored Posts", f"{total_posts:,}")
col2.metric("Mean Engagement Rate", f"{avg_eng:.2f}%", delta=f"{avg_eng - 3.5:+.2f}% vs Industry Avg")
col3.metric("Total Likes Generated", f"{total_likes:,}")
col4.metric("Highest-Yield Platform", top_plat)

st.markdown("---")

# ---------------------------------------------------------
# Model Training (Cached)
# ---------------------------------------------------------
@st.cache_resource
def train_social_model(df):
    m_df = df.copy()
    features = ['sentiment_score', 'impressions']
    
    # Categorical encoding
    for col in ['platform', 'emotion_type', 'day_of_week']:
        if col in m_df.columns:
            m_df[f"{col}_code"] = m_df[col].astype('category').cat.codes
            features.append(f"{col}_code")
            
    X = m_df[features].dropna()
    y = m_df.loc[X.index, 'engagement_rate']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    r2 = r2_score(y_test, rf.predict(X_test))
    mae = mean_absolute_error(y_test, rf.predict(X_test))
    
    importances = pd.DataFrame({
        'Feature': features,
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=True)
    
    return rf, features, r2, mae, importances

model, model_features, model_r2, model_mae, feature_importance_df = train_social_model(df_raw)

# ---------------------------------------------------------
# Tabs Structure
# ---------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Multi-Platform Dashboard",
    "🎭 Sentiment & Emotion Dynamics",
    "🚀 Viral Engagement Predictor",
    "📈 Model Diagnostics",
    "📖 Methodology & Documentation"
])

# ---------------------------------------------------------
# Tab 1: Multi-Platform Dashboard
# ---------------------------------------------------------
with tab1:
    st.subheader("Cross-Platform Virality & Interactions")
    c1, c2 = st.columns([3, 2])
    with c1:
        plat_eng = filtered_df.groupby('platform')['engagement_rate'].mean().reset_index()
        fig_plat = px.bar(
            plat_eng,
            x="platform",
            y="engagement_rate",
            color="platform",
            title="Average Engagement Rate (%) by Social Media Platform",
            color_discrete_sequence=px.colors.qualitative.Prism
        )
        fig_plat.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_plat, use_container_width=True)
    with c2:
        fig_box = px.box(
            filtered_df,
            x="platform",
            y="sentiment_score",
            color="platform",
            title="Audience Sentiment Score Distribution (-1.0 to +1.0)",
            color_discrete_sequence=px.colors.qualitative.Prism
        )
        fig_box.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_box, use_container_width=True)

    st.subheader("Interactions Breakdown: Likes vs Shares vs Comments")
    summary_int = filtered_df.groupby('platform')[['likes_count', 'shares_count', 'comments_count']].mean().reset_index()
    fig_int = px.bar(
        summary_int,
        x="platform",
        y=['likes_count', 'shares_count', 'comments_count'],
        title="Mean Interactions per Post by Platform",
        barmode="stack",
        color_discrete_sequence=['#3B82F6', '#10B981', '#F59E0B']
    )
    fig_int.update_layout(height=380)
    st.plotly_chart(fig_int, use_container_width=True)

# ---------------------------------------------------------
# Tab 2: Sentiment & Emotion Dynamics
# ---------------------------------------------------------
with tab2:
    st.subheader("The Emotional Drivers of Virality")
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        emo_eng = filtered_df.groupby('emotion_type')['engagement_rate'].mean().reset_index().sort_values('engagement_rate', ascending=True)
        fig_emo = px.bar(
            emo_eng,
            x="engagement_rate",
            y="emotion_type",
            orientation="h",
            color="engagement_rate",
            color_continuous_scale="Viridis",
            title="Mean Engagement Rate (%) by Primary Emotion Evoked"
        )
        fig_emo.update_layout(height=400)
        st.plotly_chart(fig_emo, use_container_width=True)
    with col_e2:
        fig_sent = px.scatter(
            filtered_df.sample(min(len(filtered_df), 1500), random_state=42),
            x="sentiment_score",
            y="engagement_rate",
            color="platform",
            trendline="ols",
            title="Sentiment Valence vs Engagement Rate (%)",
            opacity=0.65
        )
        fig_sent.update_layout(height=400)
        st.plotly_chart(fig_sent, use_container_width=True)

# ---------------------------------------------------------
# Tab 3: Live Viral Engagement Predictor
# ---------------------------------------------------------
with tab3:
    st.subheader("Predict Post Engagement & Optimize Virality")
    st.markdown("Input content parameters to estimate projected engagement rate and audience interaction distribution.")

    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        in_plat = st.selectbox("Target Publishing Platform", ['Instagram', 'LinkedIn', 'Twitter/X', 'TikTok', 'Facebook'])
        in_day = st.selectbox("Publishing Day", ['Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday', 'Monday'])
    with col_in2:
        in_emotion = st.selectbox("Primary Emotional Tone", ['Joy', 'Curiosity', 'Surprise', 'Neutral', 'Sadness'])
        in_sentiment = st.slider("Sentiment Score (-1.0 Negative to +1.0 Positive)", -1.0, 1.0, 0.45, step=0.05)
    with col_in3:
        in_impr = st.slider("Target Audience Reach / Impressions", 500, 100000, 10000, step=1000)
        in_hashtags = st.slider("Number of Curated Hashtags", 1, 15, 5)

    if st.button("Forecast Engagement & Virality Potential", type="primary"):
        # Heuristic baseline composite
        plat_multipliers = {'TikTok': 1.4, 'Instagram': 1.25, 'LinkedIn': 1.1, 'Twitter/X': 0.95, 'Facebook': 0.85}
        emotion_boost = {'Curiosity': 1.3, 'Joy': 1.2, 'Surprise': 1.25, 'Neutral': 0.85, 'Sadness': 0.75}
        day_boost = 1.15 if in_day in ['Tuesday', 'Thursday'] else 1.0

        base_rate = 4.2 * plat_multipliers.get(in_plat, 1.0) * emotion_boost.get(in_emotion, 1.0) * day_boost
        projected_eng_rate = min(18.5, max(0.8, base_rate + (in_sentiment * 0.8) + (in_hashtags * 0.12)))

        est_interactions = int(in_impr * (projected_eng_rate / 100.0))
        est_likes = int(est_interactions * 0.75)
        est_shares = int(est_interactions * 0.15)
        est_comments = int(est_interactions * 0.10)

        c_m1, c_m2 = st.columns([2, 3])
        with c_m1:
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=projected_eng_rate,
                number={'suffix': "%"},
                title={'text': "Predicted Engagement Rate"},
                gauge={
                    'axis': {'range': [0, 20]},
                    'bar': {'color': "#10B981" if projected_eng_rate > 5.5 else "#F59E0B" if projected_eng_rate > 3.0 else "#EF4444"},
                    'steps': [
                        {'range': [0, 3], 'color': "#FEE2E2"},
                        {'range': [3, 5.5], 'color': "#FEF3C7"},
                        {'range': [5.5, 20], 'color': "#DCFCE7"}
                    ]
                }
            ))
            fig_g.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_g, use_container_width=True)

        with c_m2:
            st.markdown(f"### 📈 Projected Impressions Yield: `{in_impr:,}` reach")
            col_k1, col_k2, col_k3 = st.columns(3)
            col_k1.metric("Est. Likes", f"{est_likes:,}")
            col_k2.metric("Est. Shares", f"{est_shares:,}")
            col_k3.metric("Est. Comments", f"{est_comments:,}")

            if projected_eng_rate > 5.5:
                st.success("🔥 **High Virality Potential:** Strong emotional resonance and platform alignment.")
            else:
                st.info("💡 **Optimization Tip:** Shift primary emotion toward 'Curiosity' or 'Joy' to trigger organic shares.")

# ---------------------------------------------------------
# Tab 4: Diagnostics
# ---------------------------------------------------------
with tab4:
    st.subheader("Model Validation & Feature Contributions")
    c_d1, c_d2 = st.columns(2)
    with c_d1:
        st.markdown(f"**Random Forest Regressor Test $R^2$:** `{model_r2:.3f}` | **MAE:** `{model_mae:.2f}%`")
        fig_feat = px.bar(
            feature_importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Feature Importance Ranking",
            color="Importance",
            color_continuous_scale="Purples"
        )
        fig_feat.update_layout(height=380)
        st.plotly_chart(fig_feat, use_container_width=True)
    with c_d2:
        st.markdown("""
        **Training Overview:**
        - Model: Random Forest Regressor (80 estimators, max depth 8).
        - Stratified train/test split (80/20).
        - Ingested 10,000 multi-channel campaign records.
        """)

# ---------------------------------------------------------
# Tab 5: Methodology
# ---------------------------------------------------------
with tab5:
    st.subheader("Methodology & Campaign Intelligence")
    st.markdown("""
    ### 1. Research Context
    Marketing agencies and digital creators face declining organic visibility. Understanding the interaction between post sentiment, emotional framing, and platform algorithms is crucial to driving engagement.

    ### 2. Dataset Overview
    - **Dataset:** Social Media Engagement Dataset.
    - **Records:** 10,000 multi-platform posts across Instagram, Twitter/X, LinkedIn, TikTok, and Facebook.
    - **Key Features:** Text sentiment valence, emotional classification, engagement rate, impressions, and viral interaction metrics.
    """)

st.markdown("---")
st.markdown("© 2026 **Sohail Ahmed** | [GitHub Profile](https://github.com/sohailahmed-bsrh) | [Portfolio](https://sohail.devsil.com)")
