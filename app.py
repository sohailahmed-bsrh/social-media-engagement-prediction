import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Social Media Engagement Intelligence | Sohail Ahmed",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Custom CSS & Typography
# ---------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stAppViewContainer"] {
    background-color: #F8FAFC;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
    padding: 2rem 2.25rem;
    border-radius: 16px;
    color: #FFFFFF;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
}

.hero-badge {
    display: inline-block;
    background: rgba(56, 189, 248, 0.16);
    color: #7DD3FC;
    border: 1px solid rgba(125, 211, 252, 0.35);
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.75rem;
}

.hero-title {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 0 0 0.4rem 0;
    color: #FFFFFF;
    line-height: 1.2;
}

.hero-subtitle {
    font-size: 0.98rem;
    color: #CBD5E1;
    margin: 0;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}

.kpi-label {
    font-size: 0.76rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.35rem;
}

.kpi-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
}

.kpi-sub {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.25rem;
}

.sidebar-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
    font-size: 0.86rem;
    color: #334155;
}

.app-footer {
    text-align: center;
    color: #64748B;
    font-size: 0.85rem;
    padding: 1.5rem 0 0.5rem 0;
    border-top: 1px solid #E2E8F0;
    margin-top: 2.5rem;
}
</style>
""",
    unsafe_allow_html=True,
)


def render_kpi(label: str, value: str, sub: str = "") -> None:
    sub_html = f"<div class='kpi-sub'>{sub}</div>" if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Inter, sans-serif", color="#0F172A", size=12),
        title_font=dict(size=15, color="#0F172A"),
        margin=dict(l=20, r=20, t=50, b=30),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
    )
    return fig


# ---------------------------------------------------------
# Data Loading & Caching
# ---------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    possible_paths = [
        os.path.join(os.path.dirname(__file__), "data", "social_engagement_data.csv"),
        os.path.join(os.path.dirname(__file__), "social_engagement_data.csv"),
        os.path.join(os.path.dirname(__file__), "dataset", "Social_Media_Engagement_Dataset.csv"),
    ]
    for path in possible_paths:
        if os.path.exists(path):
            df = pd.read_csv(path, nrows=10000)
            df["Total_Interactions"] = (
                df["likes_count"] + df["shares_count"] + df["comments_count"]
            )
            return df

    rng = np.random.default_rng(42)
    n = 1000
    platforms = ["Instagram", "Twitter/X", "LinkedIn", "TikTok", "Facebook"]
    likes = rng.integers(10, 5000, n)
    shares = rng.integers(2, 800, n)
    comments = rng.integers(1, 300, n)
    return pd.DataFrame(
        {
            "post_id": [f"P-{i:04d}" for i in range(n)],
            "platform": rng.choice(platforms, n),
            "day_of_week": rng.choice(
                ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
                n,
            ),
            "topic_category": rng.choice(
                ["Tech", "Lifestyle", "Business", "Entertainment", "Education"], n
            ),
            "sentiment_score": rng.uniform(-1.0, 1.0, n),
            "emotion_type": rng.choice(
                ["Joy", "Curiosity", "Neutral", "Surprise", "Sadness"], n
            ),
            "likes_count": likes,
            "shares_count": shares,
            "comments_count": comments,
            "impressions": rng.integers(200, 50000, n),
            "engagement_rate": rng.uniform(0.5, 12.0, n),
            "Total_Interactions": likes + shares + comments,
        }
    )


df_raw = load_data()

# ---------------------------------------------------------
# Model Training (Cached)
# ---------------------------------------------------------
@st.cache_resource
def train_social_model(df: pd.DataFrame):
    m_df = df.copy()
    num_cols = [c for c in ["sentiment_score", "impressions"] if c in m_df.columns]
    cat_cols = [
        c for c in ["platform", "emotion_type", "day_of_week"] if c in m_df.columns
    ]

    cat_mappings = {}
    features = list(num_cols)
    for col in cat_cols:
        cats = sorted(m_df[col].dropna().astype(str).unique().tolist())
        mapping = {val: idx for idx, val in enumerate(cats)}
        cat_mappings[col] = mapping
        m_df[f"{col}_code"] = m_df[col].astype(str).map(mapping).fillna(0).astype(int)
        features.append(f"{col}_code")

    X = m_df[features].dropna()
    y = m_df.loc[X.index, "engagement_rate"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)
    r2 = float(r2_score(y_test, preds))
    mae = float(mean_absolute_error(y_test, preds))

    clean_names = [f.replace("_code", "") for f in features]
    importances = pd.DataFrame(
        {"Feature": clean_names, "Importance": rf.feature_importances_}
    ).sort_values("Importance", ascending=True)

    eval_df = pd.DataFrame({"Actual": y_test.values[:300], "Predicted": preds[:300]})
    return rf, features, cat_mappings, r2, mae, importances, eval_df


model, model_features, cat_mappings, model_r2, model_mae, feature_importance_df, eval_df = train_social_model(df_raw)

# ---------------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### Social Intelligence")
    st.markdown(
        """
        <div class="sidebar-card">
            <strong>Portfolio Project</strong><br>
            Engineered by <strong>Sohail Ahmed</strong><br>
            <a href="https://sohail.devsil.com" target="_blank" style="color:#2563EB;text-decoration:none;">sohail.devsil.com</a>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### Campaign Filters")

    all_platforms = sorted(df_raw["platform"].dropna().unique().tolist())
    selected_platforms = st.multiselect("Platform", all_platforms, default=all_platforms)

    all_emotions = sorted(df_raw["emotion_type"].dropna().unique().tolist())
    selected_emotions = st.multiselect(
        "Predominant Emotion", all_emotions, default=all_emotions
    )

    all_days = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    available_days = [d for d in all_days if d in df_raw["day_of_week"].unique()]
    selected_days = st.multiselect("Day of Week", available_days, default=available_days)

filtered_df = df_raw[
    (df_raw["platform"].isin(selected_platforms))
    & (df_raw["emotion_type"].isin(selected_emotions))
    & (df_raw["day_of_week"].isin(selected_days))
]

if filtered_df.empty:
    st.warning("No posts match current filters. Showing all records.")
    filtered_df = df_raw.copy()

# ---------------------------------------------------------
# Hero Header & KPIs
# ---------------------------------------------------------
st.markdown(
    """
<div class="hero-banner">
    <div class="hero-badge">Social Analytics &bull; Virality Modeling</div>
    <h1 class="hero-title">Social Media Engagement &amp; Viral Content Predictor</h1>
    <p class="hero-subtitle">
        Multi-platform content performance analytics, sentiment-emotion correlation, and Random Forest engagement forecasting.
    </p>
</div>
""",
    unsafe_allow_html=True,
)

total_posts = len(filtered_df)
avg_eng = float(filtered_df["engagement_rate"].mean())
total_likes = int(filtered_df["likes_count"].sum())
top_plat = filtered_df.groupby("platform")["engagement_rate"].mean().idxmax()

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi("Monitored Posts", f"{total_posts:,}", "Filtered social posts")
with k2:
    render_kpi("Mean Engagement", f"{avg_eng:.2f}%", f"{avg_eng - 3.5:+.2f}% vs 3.5% avg")
with k3:
    render_kpi("Total Likes", f"{total_likes:,}", "Cumulative audience likes")
with k4:
    render_kpi("Top Platform", str(top_plat), f"Model MAE: {model_mae:.2f}%")

st.write("")

# ---------------------------------------------------------
# Tabs Structure
# ---------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Platform Overview",
        "Sentiment & Emotions",
        "Engagement Predictor",
        "Model Diagnostics",
        "Data & Methodology",
    ]
)

with tab1:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        plat_eng = (
            filtered_df.groupby("platform")["engagement_rate"]
            .mean()
            .reset_index()
            .sort_values("engagement_rate", ascending=False)
        )
        fig_plat = px.bar(
            plat_eng,
            x="platform",
            y="engagement_rate",
            color="platform",
            text_auto=".2f",
            title="Average Engagement Rate (%) by Platform",
            color_discrete_sequence=["#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#6366F1"],
        )
        fig_plat.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_plat, 380), use_container_width=True)

    with c2:
        fig_box = px.box(
            filtered_df,
            x="platform",
            y="sentiment_score",
            color="platform",
            title="Audience Sentiment Distribution (-1.0 to +1.0)",
            color_discrete_sequence=["#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#6366F1"],
        )
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_box, 380), use_container_width=True)

    summary_int = (
        filtered_df.groupby("platform")[["likes_count", "shares_count", "comments_count"]]
        .mean()
        .reset_index()
    )
    fig_int = px.bar(
        summary_int,
        x="platform",
        y=["likes_count", "shares_count", "comments_count"],
        title="Mean Interactions per Post by Platform",
        barmode="stack",
        color_discrete_sequence=["#2563EB", "#10B981", "#F59E0B"],
    )
    st.plotly_chart(style_fig(fig_int, 360), use_container_width=True)

with tab2:
    col_e1, col_e2 = st.columns(2, gap="large")
    with col_e1:
        emo_eng = (
            filtered_df.groupby("emotion_type")["engagement_rate"]
            .mean()
            .reset_index()
            .sort_values("engagement_rate", ascending=True)
        )
        fig_emo = px.bar(
            emo_eng,
            x="engagement_rate",
            y="emotion_type",
            orientation="h",
            color="engagement_rate",
            color_continuous_scale="Blues",
            text_auto=".2f",
            title="Mean Engagement Rate (%) by Primary Emotion",
        )
        st.plotly_chart(style_fig(fig_emo, 400), use_container_width=True)

    with col_e2:
        try:
            import statsmodels.api  # noqa: F401
            _trend = "ols"
        except ImportError:
            _trend = None
        sample_df = filtered_df.sample(min(len(filtered_df), 1500), random_state=42)
        fig_sent = px.scatter(
            sample_df,
            x="sentiment_score",
            y="engagement_rate",
            color="platform",
            trendline=_trend,
            title="Sentiment Score vs Engagement Rate (%)",
            opacity=0.65,
        )
        st.plotly_chart(style_fig(fig_sent, 400), use_container_width=True)

with tab3:
    st.markdown(
        "Forecast expected post engagement rate and interaction breakdown using the trained Random Forest regressor."
    )
    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        in_plat = st.selectbox(
            "Target Platform",
            list(cat_mappings.get("platform", {"Instagram": 0}).keys()),
        )
        in_day = st.selectbox(
            "Publishing Day",
            list(cat_mappings.get("day_of_week", {"Tuesday": 0}).keys()),
        )
    with col_in2:
        in_emotion = st.selectbox(
            "Primary Emotional Tone",
            list(cat_mappings.get("emotion_type", {"Joy": 0}).keys()),
        )
        in_sentiment = st.slider("Sentiment Score (-1.0 to +1.0)", -1.0, 1.0, 0.45, step=0.05)
    with col_in3:
        in_impr = st.slider("Target Impressions", 500, 100000, 10000, step=500)

    if st.button("Forecast Engagement & Virality", type="primary"):
        row_data = {
            "sentiment_score": in_sentiment,
            "impressions": in_impr,
            "platform_code": cat_mappings.get("platform", {}).get(in_plat, 0),
            "emotion_type_code": cat_mappings.get("emotion_type", {}).get(in_emotion, 0),
            "day_of_week_code": cat_mappings.get("day_of_week", {}).get(in_day, 0),
        }
        input_df = pd.DataFrame([{col: row_data.get(col, 0) for col in model_features}])
        projected_eng_rate = float(np.clip(model.predict(input_df)[0], 0.1, 25.0))

        est_interactions = int(in_impr * (projected_eng_rate / 100.0))
        est_likes = int(est_interactions * 0.75)
        est_shares = int(est_interactions * 0.15)
        est_comments = int(est_interactions * 0.10)

        c_m1, c_m2 = st.columns([2, 3], gap="large")
        with c_m1:
            fig_g = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=projected_eng_rate,
                    number={"suffix": "%"},
                    title={"text": "Predicted Engagement Rate"},
                    gauge={
                        "axis": {"range": [0, 20]},
                        "bar": {
                            "color": "#10B981"
                            if projected_eng_rate > 5.5
                            else "#F59E0B"
                            if projected_eng_rate > 3.0
                            else "#EF4444"
                        },
                        "steps": [
                            {"range": [0, 3], "color": "#FEE2E2"},
                            {"range": [3, 5.5], "color": "#FEF3C7"},
                            {"range": [5.5, 20], "color": "#DCFCE7"},
                        ],
                    },
                )
            )
            st.plotly_chart(style_fig(fig_g, 290), use_container_width=True)

        with c_m2:
            st.markdown(f"#### Estimated Yield on `{in_impr:,}` Impressions")
            col_k1, col_k2, col_k3 = st.columns(3)
            col_k1.metric("Est. Likes", f"{est_likes:,}")
            col_k2.metric("Est. Shares", f"{est_shares:,}")
            col_k3.metric("Est. Comments", f"{est_comments:,}")

            if projected_eng_rate > 5.5:
                st.success("**High Virality Potential:** Strong alignment with top-performing content patterns.")
            else:
                st.info("**Optimization Tip:** Test higher-arousal emotions (Joy, Curiosity, Surprise) and positive framing.")

with tab4:
    c_d1, c_d2 = st.columns(2, gap="large")
    with c_d1:
        fig_feat = px.bar(
            feature_importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title=f"Feature Importance (Test R²: {model_r2:.3f} | MAE: {model_mae:.2f}%)",
            color="Importance",
            color_continuous_scale="Blues",
        )
        st.plotly_chart(style_fig(fig_feat, 380), use_container_width=True)

    with c_d2:
        fig_eval = px.scatter(
            eval_df,
            x="Actual",
            y="Predicted",
            title="Predicted vs Actual Engagement Rate (%)",
            opacity=0.65,
            color_discrete_sequence=["#2563EB"],
        )
        min_v = min(eval_df["Actual"].min(), eval_df["Predicted"].min())
        max_v = max(eval_df["Actual"].max(), eval_df["Predicted"].max())
        fig_eval.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal Fit",
                line=dict(color="#94A3B8", dash="dash"),
            )
        )
        st.plotly_chart(style_fig(fig_eval, 380), use_container_width=True)

with tab5:
    st.markdown(
        """
        ### Methodology & Campaign Intelligence
        - **Scope:** Multi-platform social post analytics across Instagram, Twitter/X, LinkedIn, TikTok, and Facebook.
        - **Model:** Random Forest Regressor (`100` estimators, `max_depth=8`) trained on sentiment score, impressions, platform, emotion type, and day of week.
        """
    )
    st.download_button(
        "Download Filtered Social Posts (CSV)",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_social_engagement.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.markdown(
    """
<div class="app-footer">
    <strong>Social Media Engagement &amp; Viral Content Predictor</strong> &bull; Engineered by <strong>Sohail Ahmed</strong> &bull;
    <a href="https://sohail.devsil.com" target="_blank" style="color:#2563EB;text-decoration:none;">sohail.devsil.com</a>
</div>
""",
    unsafe_allow_html=True,
)
