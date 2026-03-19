import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pickle

st.set_page_config(
    page_title="E-Commerce Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# === CUSTOM CSS ===
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #2d3250);
        border: 1px solid #3d4470;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 5px;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #7c83fd;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #aab0d5;
        margin-top: 4px;
    }
    .user-card {
        background: linear-gradient(135deg, #1a1f35, #252b45);
        border-left: 4px solid #7c83fd;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }
    .action-high {
        background: linear-gradient(135deg, #3d1515, #5c2020);
        border-left: 4px solid #ff4b4b;
        border-radius: 8px;
        padding: 16px;
    }
    .action-mid {
        background: linear-gradient(135deg, #3d3015, #5c4a20);
        border-left: 4px solid #ffa500;
        border-radius: 8px;
        padding: 16px;
    }
    .action-low {
        background: linear-gradient(135deg, #153d20, #205c30);
        border-left: 4px solid #00c853;
        border-radius: 8px;
        padding: 16px;
    }
    .stSelectbox > div { border-radius: 8px; }
    h1 { color: #7c83fd !important; }
    h2 { color: #aab0d5 !important; }
    h3 { color: #c5cae9 !important; }
</style>
""", unsafe_allow_html=True)

# === VERİ YÜKLEME ===
@st.cache_data
def load_data():
    rfm = pd.read_csv('../data/action_results.csv')
    rfm_base = pd.read_csv('../data/rfm_features.csv')[['Customer ID', 'segment']]
    rfm = rfm.merge(rfm_base, on='Customer ID', how='left')
    conv = pd.read_csv('../data/conversion_features.csv')[['Customer ID', 'conversion_probability']]
    rfm = rfm.merge(conv, on='Customer ID', how='left')
    return rfm

@st.cache_resource
def load_models():
    with open('../data/lr_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('../data/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

rfm = load_data()
model, scaler = load_models()
features = ['recency','frequency','monetary','avg_basket','total_items','unique_products','avg_price']

# === SIDEBAR ===
with st.sidebar:
    st.markdown("## 🛒 E-Commerce\nIntelligence System")
    st.markdown("---")
    page = st.radio("", [
        "📊 Overview",
        "👥 Customer Segments",
        "🎯 Prediction Engine",
        "🧪 A/B Test Results"
    ])
    st.markdown("---")
    st.markdown(f"**Total Users:** {len(rfm):,}")
    st.markdown(f"**Churn Rate:** %{rfm['churn'].mean()*100:.1f}")
    st.markdown(f"**Avg Revenue:** ₺{rfm['monetary'].mean():,.0f}")

# =====================
# PAGE 1: OVERVIEW
# =====================
if page == "📊 Overview":
    st.title("📊 Business Overview")
    st.markdown("Real-time intelligence dashboard for e-commerce decision making.")
    st.markdown("---")

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    kpis = [
        (col1, "👥 Total Users", f"{len(rfm):,}", "#7c83fd"),
        (col2, "⚠️ Churn Rate", f"%{rfm['churn'].mean()*100:.1f}", "#ff4b4b"),
        (col3, "💰 Avg Revenue", f"₺{rfm['monetary'].mean():,.0f}", "#00c853"),
        (col4, "🔄 Avg Orders", f"{rfm['frequency'].mean():.1f}", "#ffa500"),
    ]
    for col, label, value, color in kpis:
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:{color}">{value}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("###")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎯 Action Distribution")
        action_counts = rfm['action'].value_counts()
        colors = ['#ff4b4b','#ff8c42','#ffd166','#06d6a0','#118ab2','#7c83fd']
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor('#1e2130')
        ax.set_facecolor('#1e2130')
        bars = ax.barh(action_counts.index, action_counts.values, color=colors[:len(action_counts)])
        ax.set_xlabel('Users', color='#aab0d5')
        ax.tick_params(colors='#aab0d5')
        for spine in ax.spines.values():
            spine.set_edgecolor('#3d4470')
        for bar, val in zip(bars, action_counts.values):
            ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height()/2,
                   f'{val:,}', va='center', color='#aab0d5', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.subheader("🏆 Customer Segments")
        seg_counts = rfm['segment'].value_counts()
        colors_pie = ['#7c83fd','#00c853','#ffa500','#ff4b4b']
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor('#1e2130')
        ax.set_facecolor('#1e2130')
        wedges, texts, autotexts = ax.pie(
            seg_counts, labels=seg_counts.index,
            autopct='%1.1f%%', colors=colors_pie,
            textprops={'color': '#aab0d5'}
        )
        for at in autotexts:
            at.set_color('white')
            at.set_fontweight('bold')
        plt.tight_layout()
        st.pyplot(fig)

# =====================
# PAGE 2: SEGMENTS
# =====================
elif page == "👥 Customer Segments":
    st.title("👥 Customer Segmentation")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    plots = [
        (col1, 'recency', '#ff4b4b', 'Recency (days)'),
        (col2, 'frequency', '#7c83fd', 'Frequency (orders)'),
        (col3, 'monetary', '#00c853', 'Monetary (₺)'),
    ]
    for col, feat, color, label in plots:
        with col:
            fig, ax = plt.subplots(figsize=(5, 3))
            fig.patch.set_facecolor('#1e2130')
            ax.set_facecolor('#1e2130')
            data = rfm[feat].clip(upper=rfm[feat].quantile(0.99))
            ax.hist(data, bins=30, color=color, alpha=0.8, edgecolor='none')
            ax.set_title(label, color='#aab0d5', fontsize=10)
            ax.tick_params(colors='#aab0d5', labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor('#3d4470')
            plt.tight_layout()
            st.pyplot(fig)

    st.subheader("📋 Segment Summary")
    seg_summary = rfm.groupby('segment').agg(
        Users=('Customer ID','count'),
        Avg_Recency=('recency','mean'),
        Avg_Frequency=('frequency','mean'),
        Avg_Monetary=('monetary','mean'),
        Churn_Rate=('churn','mean')
    ).round(2)
    seg_summary['Churn_Rate'] = (seg_summary['Churn_Rate']*100).round(1).astype(str) + '%'
    seg_summary['Avg_Monetary'] = '₺' + seg_summary['Avg_Monetary'].round(0).astype(int).astype(str)
    st.dataframe(seg_summary, use_container_width=True)

# =====================
# PAGE 3: PREDICTION
# =====================
elif page == "🎯 Prediction Engine":
    st.title("🎯 AI Prediction Engine")
    st.markdown("Select a customer to get real-time churn risk, conversion probability, and recommended action.")
    st.markdown("---")

    customer_ids = rfm['Customer ID'].astype(int).sort_values().tolist()
    selected_id = st.selectbox("🔍 Select Customer ID", customer_ids)
    user = rfm[rfm['Customer ID'] == selected_id].iloc[0]

    col1, col2, col3 = st.columns(3)

    # Churn gauge
    churn_prob = user['churn_probability']
    conv_prob = user.get('conversion_probability', 0.5)
    if pd.isna(conv_prob):
        conv_prob = 0.5

    churn_color = '#ff4b4b' if churn_prob > 0.7 else '#ffa500' if churn_prob > 0.4 else '#00c853'
    conv_color = '#00c853' if conv_prob > 0.5 else '#ffa500'

    col1.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:{churn_color}">%{churn_prob*100:.1f}</div>
        <div class="metric-label">⚠️ Churn Risk</div>
    </div>""", unsafe_allow_html=True)

    col2.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:{conv_color}">%{conv_prob*100:.1f}</div>
        <div class="metric-label">🛒 Conversion Prob.</div>
    </div>""", unsafe_allow_html=True)

    col3.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:#7c83fd"> ₺{user['monetary']:,.0f}</div>
        <div class="metric-label">💰 Total Revenue</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("###")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Customer Profile")
        st.markdown(f"""
        <div class="user-card">
            <b>Customer ID:</b> {int(user['Customer ID'])}<br>
            <b>Segment:</b> {user['segment']}<br>
            <b>Recency:</b> {int(user['recency'])} days ago<br>
            <b>Frequency:</b> {int(user['frequency'])} orders<br>
            <b>Avg Basket:</b> ₺{user['avg_basket']:.2f}<br>
            <b>Unique Products:</b> {int(user['unique_products'])}
        </div>""", unsafe_allow_html=True)

    with col2:
        st.subheader("🤖 Recommended Action")
        action_class = 'action-high' if churn_prob > 0.7 else 'action-mid' if churn_prob > 0.4 else 'action-low'
        st.markdown(f"""
        <div class="{action_class}">
            <h3 style="margin:0;color:white">🎯 {user['action']}</h3>
            <p style="margin-top:8px;color:#ddd">{user['action_detail']}</p>
        </div>""", unsafe_allow_html=True)

        # Mini bar chart
        fig, ax = plt.subplots(figsize=(5, 2))
        fig.patch.set_facecolor('#1e2130')
        ax.set_facecolor('#1e2130')
        metrics = ['Churn Risk', 'Conv. Prob']
        values = [churn_prob*100, conv_prob*100]
        colors_bar = [churn_color, conv_color]
        ax.barh(metrics, values, color=colors_bar, height=0.4)
        ax.set_xlim(0, 100)
        ax.tick_params(colors='#aab0d5')
        for spine in ax.spines.values():
            spine.set_edgecolor('#3d4470')
        for i, v in enumerate(values):
            ax.text(v+1, i, f'%{v:.1f}', va='center', color='white', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)

# =====================
# PAGE 4: A/B TEST
# =====================
elif page == "🧪 A/B Test Results":
    st.title("🧪 A/B Test Results")
    st.markdown("Statistical validation of the 10% discount retention campaign.")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    ab_kpis = [
        (col1, "Group A", "%15.5", "#aab0d5"),
        (col2, "Group B", "%19.9", "#7c83fd"),
        (col3, "Lift", "%28.4", "#00c853"),
        (col4, "P-value", "0.0123", "#ffa500"),
    ]
    for col, label, value, color in ab_kpis:
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:{color}">{value}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("###")
    st.success("✅ Result is statistically significant (p=0.0123 < 0.05) — The 10% discount campaign increased conversion by 28.4%")

    img = plt.imread('../data/ab_test_results.png')
    st.image(img, use_container_width=True)