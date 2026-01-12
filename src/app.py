"""
Streamlit UI for ML Pipeline Demo.

A beautiful, interactive interface for sentiment analysis.
"""

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from pipeline import SentimentPipeline, get_sample_data

# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CUSTOM CSS
# =============================================================================

st.markdown(
    """
<style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Hero section */
    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 0;
    }
    
    .hero-subtitle {
        text-align: center;
        color: #6b7280;
        font-size: 1.2rem;
        margin-top: 0.5rem;
        margin-bottom: 2rem;
    }
    
    /* Sentiment cards */
    .sentiment-card {
        padding: 1.5rem;
        border-radius: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    .positive-card {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border-left: 4px solid #28a745;
    }
    
    .negative-card {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border-left: 4px solid #dc3545;
    }
    
    .sentiment-label {
        font-size: 0.875rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .confidence-bar {
        height: 8px;
        border-radius: 4px;
        background: #e5e7eb;
        overflow: hidden;
        margin-top: 0.5rem;
    }
    
    .confidence-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.5s ease;
    }
    
    /* Metric cards */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 1rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        text-align: center;
        border: 1px solid #e5e7eb;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    
    .metric-label {
        font-size: 0.875rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Sidebar */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-weight: 600;
        border-radius: 0.5rem;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Text area */
    .stTextArea textarea {
        border-radius: 0.75rem;
        border: 2px solid #e5e7eb;
        font-size: 1rem;
    }
    
    .stTextArea textarea:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* History items */
    .history-item {
        padding: 0.75rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
        font-size: 0.875rem;
        border-left: 3px solid;
    }
    
    .history-positive {
        background: #f0fdf4;
        border-left-color: #22c55e;
    }
    
    .history-negative {
        background: #fef2f2;
        border-left-color: #ef4444;
    }
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# SESSION STATE
# =============================================================================


@st.cache_resource
def load_pipeline():
    """Load the ML pipeline (cached)."""
    pipeline = SentimentPipeline(model_dir="models")
    try:
        pipeline.load_model(version="v1")
        return pipeline, True
    except FileNotFoundError:
        return pipeline, False


def init_session_state():
    """Initialize session state variables."""
    if "history" not in st.session_state:
        st.session_state.history = []
    if "total_analyzed" not in st.session_state:
        st.session_state.total_analyzed = 0


# =============================================================================
# COMPONENTS
# =============================================================================


def render_header():
    """Render the hero header."""
    st.markdown(
        '<h1 class="hero-title">🎯 Sentiment Analyzer</h1>', unsafe_allow_html=True
    )
    st.markdown(
        '<p class="hero-subtitle">Powered by Machine Learning • Real-time Text Analysis</p>',
        unsafe_allow_html=True,
    )


def render_metrics(pipeline, model_loaded):
    """Render metric cards."""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{"✓" if model_loaded else "✗"}</div>
                <div class="metric-label">Model Status</div>
            </div>
        """,
            unsafe_allow_html=True,
        )

    with col2:
        accuracy = pipeline.metrics.get("accuracy", 0) * 100 if model_loaded else 0
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{accuracy:.1f}%</div>
                <div class="metric-label">Accuracy</div>
            </div>
        """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{st.session_state.total_analyzed}</div>
                <div class="metric-label">Texts Analyzed</div>
            </div>
        """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">v1</div>
                <div class="metric-label">Model Version</div>
            </div>
        """,
            unsafe_allow_html=True,
        )


def render_result(result):
    """Render a single prediction result."""
    sentiment = result["sentiment"]
    confidence = result["confidence"]
    text = result["text"]

    card_class = "positive-card" if sentiment == "positive" else "negative-card"
    emoji = "😊" if sentiment == "positive" else "😞"
    color = "#28a745" if sentiment == "positive" else "#dc3545"

    st.markdown(
        f"""
        <div class="sentiment-card {card_class}">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span class="sentiment-label" style="color: {color};">
                    {emoji} {sentiment.upper()}
                </span>
                <span style="font-weight: 600; color: {color};">
                    {confidence:.1%} confident
                </span>
            </div>
            <p style="margin: 1rem 0 0.5rem 0; color: #374151; font-size: 1rem;">
                "{text}"
            </p>
            <div class="confidence-bar">
                <div class="confidence-fill" style="width: {confidence*100}%; background: {color};"></div>
            </div>
        </div>
    """,
        unsafe_allow_html=True,
    )


def render_sidebar():
    """Render the sidebar with history and controls."""
    with st.sidebar:
        st.markdown("### 📊 Analysis History")

        if st.session_state.history:
            # Show count
            pos_count = sum(
                1 for h in st.session_state.history if h["sentiment"] == "positive"
            )
            neg_count = len(st.session_state.history) - pos_count
            st.markdown(
                f"""
                <div style="display: flex; gap: 1rem; margin-bottom: 1rem;">
                    <span style="background: #d4edda; padding: 0.25rem 0.75rem; border-radius: 1rem; font-size: 0.8rem;">
                        😊 {pos_count} positive
                    </span>
                    <span style="background: #f8d7da; padding: 0.25rem 0.75rem; border-radius: 1rem; font-size: 0.8rem;">
                        😞 {neg_count} negative
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Show recent history with better formatting
            for item in reversed(st.session_state.history[-8:]):
                sentiment = item["sentiment"]
                confidence = item["confidence"]
                text = item["text"]

                bg_color = "#f0fdf4" if sentiment == "positive" else "#fef2f2"
                border_color = "#22c55e" if sentiment == "positive" else "#ef4444"
                emoji = "😊" if sentiment == "positive" else "😞"

                st.markdown(
                    f"""
                    <div style="
                        background: {bg_color};
                        border-left: 3px solid {border_color};
                        padding: 0.6rem 0.8rem;
                        border-radius: 0.5rem;
                        margin-bottom: 0.5rem;
                        font-size: 0.85rem;
                    ">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.25rem;">
                            <span>{emoji} <strong>{sentiment.title()}</strong></span>
                            <span style="color: #6b7280; font-size: 0.75rem;">{confidence:.0%}</span>
                        </div>
                        <div style="color: #374151; line-height: 1.3;">
                            "{text[:50]}{'...' if len(text) > 50 else ''}"
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state.history = []
                st.session_state.total_analyzed = 0
                st.rerun()
        else:
            st.markdown(
                """
                <div style="text-align: center; padding: 2rem 1rem; color: #9ca3af;">
                    <div style="font-size: 2rem; margin-bottom: 0.5rem;">📝</div>
                    <div>No history yet</div>
                    <div style="font-size: 0.8rem;">Analyze some text to get started!</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("### 🎯 Quick Examples")

        examples = [
            "This product exceeded my expectations!",
            "Terrible customer service experience.",
            "The delivery was fast and efficient.",
            "I'm disappointed with the quality.",
        ]

        for example in examples:
            if st.button(f'"{example[:30]}..."', key=example, use_container_width=True):
                st.session_state.example_text = example
                st.rerun()

        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown(
            """
        This app uses a **Logistic Regression** model trained on sentiment data.
        
        **Tech Stack:**
        - 🐍 Python
        - 🤖 scikit-learn
        - 🎨 Streamlit
        - ⚡ FastAPI (API)
        """
        )


# =============================================================================
# MAIN APP
# =============================================================================


def main():
    """Main application."""
    init_session_state()
    pipeline, model_loaded = load_pipeline()

    render_header()
    render_sidebar()

    # Check if model needs training
    if not model_loaded:
        st.warning("⚠️ No trained model found. Training now...")
        with st.spinner("Training model..."):
            texts, labels = get_sample_data()
            pipeline.train(texts, labels)
            pipeline.save_model(version="v1")
            st.success("✅ Model trained successfully!")
            st.rerun()

    # Metrics row
    st.markdown("<br>", unsafe_allow_html=True)
    render_metrics(pipeline, model_loaded)
    st.markdown("<br>", unsafe_allow_html=True)

    # Main input section
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### ✍️ Enter Text to Analyze")

        # Check for example text and set it in session state
        if "example_text" in st.session_state:
            st.session_state.text_input = st.session_state.example_text
            del st.session_state.example_text

        # Initialize text_input in session state if not present
        if "text_input" not in st.session_state:
            st.session_state.text_input = ""

        text_input = st.text_area(
            "Enter one or more sentences (one per line for batch analysis):",
            height=150,
            placeholder="Type or paste your text here...\n\nExample:\nThis product is amazing!\nTerrible experience, would not recommend.",
            label_visibility="collapsed",
            key="text_input",
        )

        col_btn1, col_btn2, _ = st.columns([1, 1, 2])

        with col_btn1:
            analyze_clicked = st.button(
                "🔍 Analyze", use_container_width=True, type="primary"
            )

        with col_btn2:
            if st.button("🎲 Random", use_container_width=True):
                import random

                samples = [
                    "Absolutely love this product! Best purchase ever.",
                    "Complete waste of money. Very disappointed.",
                    "Great quality and fast shipping!",
                    "The worst customer service I've ever experienced.",
                    "Highly recommend to everyone!",
                    "Not worth the price at all.",
                ]
                st.session_state.example_text = random.choice(samples)
                st.rerun()

    with col2:
        st.markdown("### 📈 Results")
        results_container = st.container()

    # Process input
    if analyze_clicked and text_input.strip():
        texts = [t.strip() for t in text_input.strip().split("\n") if t.strip()]

        with results_container:
            with st.spinner("Analyzing..."):
                time.sleep(0.3)  # Small delay for effect
                results = pipeline.predict(texts)

                for result in results:
                    render_result(result)
                    st.session_state.history.append(result)
                    st.session_state.total_analyzed += 1

    elif analyze_clicked:
        with results_container:
            st.warning("Please enter some text to analyze.")

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #9ca3af; font-size: 0.875rem;">
            Built with ❤️ using Streamlit • 
            <a href="https://github.com/AmirhosseinOlyaei/ml-pipeline-demo" style="color: #667eea;">View on GitHub</a>
        </div>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
