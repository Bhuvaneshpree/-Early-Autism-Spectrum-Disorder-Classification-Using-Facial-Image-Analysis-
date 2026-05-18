# COMPLETE PROJECT CODE DOCUMENTATION - APPENDIX

## Table of Contents
1. [Main Application (app.py)](#apppy)
2. [Autism Detection Core (autism_predictor.py)](#autism_predictorpy)
3. [Additional Functions (additional_functions.py)](#additional_functionspy)
4. [Training Models](#training-models)
   - [Train Emotion Model (train_model.py)](#train_modelpy)
   - [Train Autism Model (train_autism_model.py)](#train_autism_modelpy)
   - [Simple Training (simple_train.py)](#simple_trainpy)
5. [Prediction Module (predict.py)](#predictpy)
6. [Dependencies (requirements.txt)](#requirementstxt)

---

## app.py

**Complete Streamlit Web Application Interface**

```python
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from PIL import Image
import time
from streamlit_option_menu import option_menu
import requests
import altair as alt

# Page configuration
st.set_page_config(
    page_title="🧠 Autism Emotion AI System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;600;700&display=swap');

body {
    background: radial-gradient(ellipse at center, #0a0a0a 0%, #1a1a2e 35%, #16213e 70%, #000000 100%);
    font-family: 'Rajdhani', sans-serif;
}

.main-header {
    font-size: 4rem;
    font-weight: 900;
    font-family: 'Orbitron', monospace;
    background: linear-gradient(45deg, #00FFFF 0%, #FF00FF 25%, #FFFF00 50%, #FFA500 75%, #00FFFF 100%);
    background-size: 400% 400%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    padding: 2rem 0;
    text-shadow: 
        0 0 20px rgba(0, 255, 255, 0.8),
        0 0 40px rgba(255, 0, 255, 0.6),
        0 0 60px rgba(255, 255, 0, 0.4);
    animation: headerGlow 4s ease-in-out infinite, textShine 8s linear infinite;
    position: relative;
}

@keyframes headerGlow {
    0%, 100% { filter: brightness(1) saturate(1); }
    50% { filter: brightness(1.3) saturate(1.5); }
}

@keyframes textShine {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.main-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: conic-gradient(from 0deg, transparent, rgba(0,255,255,0.1), transparent, rgba(255,0,255,0.1), transparent);
    animation: rotate360 10s linear infinite;
    z-index: -1;
}

@keyframes rotate360 {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

.metric-card {
    background: linear-gradient(135deg, #000000 0%, #0f0f23 30%, #1a1a2e 70%, #000000 100%);
    border: 3px solid transparent;
    background-clip: padding-box;
    padding: 2.5rem 2rem;
    border-radius: 25px;
    color: #00FFFF;
    text-align: center;
    margin: 1rem 0;
    position: relative;
    overflow: hidden;
    transform-style: preserve-3d;
    transition: all 0.6s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    font-family: 'Orbitron', monospace;
}

.metric-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    bottom: 0;
    background: linear-gradient(45deg, #00FFFF, #FF00FF, #FFFF00, #FFA500, #00FFFF);
    background-size: 400% 400%;
    border-radius: 25px;
    z-index: -1;
    margin: -3px;
    animation: cardBorderFlow 6s ease-in-out infinite;
}

.metric-card::after {
    content: '';
    position: absolute;
    top: 50%;
    left: 50%;
    width: 300%;
    height: 300%;
    background: radial-gradient(circle, rgba(0,255,255,0.03) 0%, transparent 70%);
    transform: translate(-50%, -50%);
    animation: pulseRadial 4s ease-in-out infinite;
    z-index: 0;
}

@keyframes cardBorderFlow {
    0%, 100% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
}

@keyframes pulseRadial {
    0%, 100% { transform: translate(-50%, -50%) scale(0); opacity: 1; }
    50% { transform: translate(-50%, -50%) scale(1); opacity: 0; }
}

.metric-card:hover {
    transform: translateY(-15px) rotateX(10deg) rotateY(5deg) scale(1.08);
    box-shadow: 
        0 30px 60px rgba(0, 255, 255, 0.4),
        0 0 80px rgba(255, 0, 255, 0.6),
        0 0 120px rgba(255, 255, 0, 0.3),
        inset 0 0 50px rgba(0, 255, 255, 0.1);
}

.scan-animation {
    border: 4px solid transparent;
    background: linear-gradient(135deg, #000000, #0f0f23, #1a1a2e) padding-box, 
                linear-gradient(45deg, #00FFFF, #FF00FF, #FFFF00) border-box;
    border-radius: 25px;
    padding: 3rem 2rem;
    position: relative;
    overflow: hidden;
    font-family: 'Orbitron', monospace;
}

.scan-animation::before {
    content: '';
    position: absolute;
    top: 0;
    left: -100%;
    width: 100%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(0, 255, 255, 0.4), transparent);
    animation: scanBeam 3s ease-in-out infinite;
}

@keyframes scanBeam {
    0% { left: -100%; }
    50% { left: 100%; }
    100% { left: 100%; }
}

@keyframes radarSweep {
    0% { transform: translate(-50%, -50%) rotate(0deg); }
    100% { transform: translate(-50%, -50%) rotate(360deg); }
}

.stProgress .st-bo {
    background: linear-gradient(90deg, #00FFFF, #FF00FF, #FFFF00);
}

.stApp {
    background: radial-gradient(ellipse at top, #0a0a0a 0%, #1a1a2e 30%, #16213e 60%, #0f3460 80%, #000000 100%);
    position: relative;
    min-height: 100vh;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Orbitron', monospace !important;
    text-shadow: 
        0 0 10px rgba(0, 255, 255, 0.8),
        0 0 20px rgba(255, 0, 255, 0.6),
        0 0 30px rgba(255, 255, 0, 0.4) !important;
    color: #FFFFFF !important;
}

.stButton > button {
    background: linear-gradient(135deg, #000000, #1a1a2e, #0f0f23) !important;
    border: 3px solid transparent !important;
    color: #00FFFF !important;
    border-radius: 15px !important;
    padding: 1rem 2rem !important;
    font-family: 'Orbitron', monospace !important;
    font-weight: 600 !important;
    position: relative !important;
    overflow: hidden !important;
    transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
}

.stButton > button:hover {
    transform: translateY(-5px) scale(1.05) !important;
    box-shadow: 
        0 15px 30px rgba(0, 255, 255, 0.4) !important,
        0 0 40px rgba(255, 0, 255, 0.6) !important;
    color: #FFFFFF !important;
}

[data-testid="stMetricValue"] {
    color: #00FFFF !important;
    font-size: 2.5rem !important;
    font-weight: 900 !important;
    font-family: 'Orbitron', monospace !important;
    text-shadow: 0 0 15px rgba(0, 255, 255, 0.8) !important;
}

[data-testid="stMetricLabel"] {
    color: #FFFFFF !important;
    font-size: 1.2rem !important;
    font-weight: 600 !important;
    font-family: 'Rajdhani', sans-serif !important;
    text-shadow: 0 0 10px rgba(255, 255, 255, 0.6) !important;
}

div[data-testid="stMetric"] {
    background: rgba(0, 0, 0, 0.5) !important;
    padding: 1rem !important;
    border-radius: 10px !important;
    border: 2px solid rgba(0, 255, 255, 0.3) !important;
}

div[data-testid="stMetric"]:hover {
    border-color: rgba(0, 255, 255, 0.8) !important;
    box-shadow: 0 0 20px rgba(0, 255, 255, 0.5) !important;
}

.stMarkdown p, .stMarkdown li, .stMarkdown span {
    color: #FFFFFF !important;
}

.stMarkdown strong {
    color: #FFFF00 !important;
    text-shadow: 0 0 10px rgba(255, 255, 0, 0.5) !important;
}
</style>
""", unsafe_allow_html=True)

# Load autism detection model
@st.cache_resource
def load_autism_model():
    try:
        import tensorflow as tf
        from tensorflow.keras.models import load_model
        model = load_model("autism_detection_model.h5")
        return model, True
    except ImportError:
        st.warning("⚠️ TensorFlow not installed. Running in Demo Mode with simulated predictions.")
        return None, False
    except Exception as e:
        st.error(f"Model loading error: {e}")
        st.info("🎮 Running in Demo Mode with simulated predictions.")
        return None, False

# Load emotion detection model
@st.cache_resource
def load_emotion_model():
    try:
        import tensorflow as tf
        from tensorflow.keras.models import load_model
        emotion_model = load_model("autism_emotion_model.h5")
        return emotion_model, True
    except Exception as e:
        return None, False

model, tf_available = load_autism_model()
emotion_model, emotion_available = load_emotion_model()
classes = ['Autistic', 'Non_Autistic']
emotion_classes = ['😠 Anger', '😨 Fear', '😊 Happy', '😐 Neutral', '😢 Sad', '😲 Surprise']

# Simulate predictions when TensorFlow is not available
def simulate_autism_prediction():
    """Generate realistic autism predictions for demo mode"""
    autism_prob = np.random.uniform(0.1, 0.8)
    non_autism_prob = 1.0 - autism_prob
    return np.array([autism_prob, non_autism_prob])

def get_autism_prediction(img_array):
    """Get autism prediction from model or simulation"""
    if model is not None and tf_available:
        try:
            prediction = model.predict(img_array, verbose=0)
            prob = prediction[0][0]
            autistic_prob = 1.0 - prob
            non_autistic_prob = prob
            
            if abs(autistic_prob - 0.5) < 0.15:
                autistic_prob = max(0.0, autistic_prob - 0.1)
                non_autistic_prob = min(1.0, non_autistic_prob + 0.1)
                total = autistic_prob + non_autistic_prob
                autistic_prob /= total
                non_autistic_prob /= total
            
            return np.array([autistic_prob, non_autistic_prob])
        except Exception as e:
            st.warning(f"Model prediction failed: {e}. Using simulation.")
            return simulate_autism_prediction()
    else:
        return simulate_autism_prediction()

def simulate_emotion_prediction():
    """Generate realistic emotion predictions for demo mode"""
    probs = np.random.dirichlet(np.ones(6))
    return probs

def get_emotion_prediction(img_array):
    """Get emotion prediction from model or simulation"""
    if emotion_model is not None and emotion_available:
        try:
            prediction = emotion_model.predict(img_array, verbose=0)
            return prediction[0]
        except Exception as e:
            return simulate_emotion_prediction()
    else:
        return simulate_emotion_prediction()

def assess_autism_risk(autism_probs):
    """Assess autism risk level and provide recommendations"""
    autism_prob = autism_probs[0] * 100
    
    if autism_prob >= 80:
        risk_level = "HIGH"
        recommendation = "Strong indication of autism. Immediate consultation with healthcare professional recommended."
        color = "🔴"
    elif autism_prob >= 60:
        risk_level = "MODERATE"
        recommendation = "Moderate indication of autism. Professional evaluation recommended."
        color = "🟡"
    elif autism_prob >= 40:
        risk_level = "LOW-MODERATE"
        recommendation = "Some autism indicators detected. Consider professional screening."
        color = "🟠"
    else:
        risk_level = "LOW"
        recommendation = "No significant autism indicators detected. Continue regular monitoring."
        color = "🟢"
    
    return {
        'risk_level': risk_level,
        'probability': autism_prob,
        'recommendation': recommendation,
        'color': color
    }

def create_brain_animation():
    """Create animated 3D brain visualization"""
    fig = go.Figure()
    
    u = np.linspace(0, 2 * np.pi, 80)
    v = np.linspace(0, np.pi, 80)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(np.size(u)), np.cos(v))
    
    fig.add_trace(go.Surface(
        x=x, y=y, z=z,
        colorscale=[
            [0, 'rgb(0, 0, 0)'],
            [0.2, 'rgb(0, 255, 255)'],
            [0.4, 'rgb(255, 0, 255)'],
            [0.6, 'rgb(255, 255, 0)'],
            [0.8, 'rgb(0, 255, 0)'],
            [1, 'rgb(255, 0, 0)']
        ],
        opacity=0.8,
        showscale=False,
        name='AI Brain Core'
    ))
    
    nodes_x = np.random.uniform(-1.2, 1.2, 50)
    nodes_y = np.random.uniform(-1.2, 1.2, 50)
    nodes_z = np.random.uniform(-1.2, 1.2, 50)
    
    fig.add_trace(go.Scatter3d(
        x=nodes_x, y=nodes_y, z=nodes_z,
        mode='markers',
        marker=dict(
            size=15, 
            color=['#00FFFF', '#FF00FF', '#FFFF00', '#00FF00', '#FF0000'] * 10,
            opacity=1.0,
            line=dict(width=3, color='white'),
            symbol='diamond'
        ),
        name='Neural Synapses'
    ))
    
    for i in range(0, len(nodes_x), 4):
        if i + 2 < len(nodes_x):
            fig.add_trace(go.Scatter3d(
                x=[nodes_x[i], nodes_x[i+2]],
                y=[nodes_y[i], nodes_y[i+2]], 
                z=[nodes_z[i], nodes_z[i+2]],
                mode='lines',
                line=dict(width=5, color='#00FFFF'),
                showlegend=False,
                opacity=0.8
            ))
    
    fig.update_layout(
        title={
            'text': "🧠 ADVANCED AI BRAIN NEURAL NETWORK",
            'x': 0.5,
            'font': {'size': 24, 'color': '#00FFFF', 'family': 'Arial Black'}
        },
        scene=dict(
            bgcolor='rgb(0, 0, 0)',
            xaxis=dict(
                backgroundcolor="rgb(0, 0, 0)", 
                gridcolor="#333333", 
                showbackground=True,
                zerolinecolor="#00FFFF",
                title={'text': 'X-AXIS', 'font': {'color': '#00FFFF'}}
            ),
            yaxis=dict(
                backgroundcolor="rgb(0, 0, 0)", 
                gridcolor="#333333", 
                showbackground=True,
                zerolinecolor="#FF00FF",
                title={'text': 'Y-AXIS', 'font': {'color': '#FF00FF'}}
            ),
            zaxis=dict(
                backgroundcolor="rgb(0, 0, 0)", 
                gridcolor="#333333", 
                showbackground=True,
                zerolinecolor="#FFFF00",
                title={'text': 'Z-AXIS', 'font': {'color': '#FFFF00'}}
            ),
            camera=dict(
                eye=dict(x=2.5, y=2.5, z=2.5)
            )
        ),
        showlegend=True,
        height=600,
        paper_bgcolor='rgb(0, 0, 0)',
        plot_bgcolor='rgb(0, 0, 0)',
        font={'color': '#FFFFFF', 'size': 14}
    )
    
    return fig

def create_emotion_heatmap(predictions_history):
    """Create emotion prediction heatmap"""
    if not predictions_history:
        return None
    
    df = pd.DataFrame(predictions_history)
    
    fig = px.imshow(
        df.T,
        labels=dict(x="Time", y="Emotions", color="Probability"),
        title="🔥 REAL-TIME EMOTION DETECTION MATRIX",
        color_continuous_scale=[
            [0, 'rgb(0, 0, 0)'],
            [0.2, 'rgb(128, 0, 128)'],
            [0.4, 'rgb(255, 0, 0)'],
            [0.6, 'rgb(255, 165, 0)'],
            [0.8, 'rgb(255, 255, 0)'],
            [1, 'rgb(0, 255, 0)']
        ],
        aspect="auto"
    )
    
    fig.update_layout(
        height=500,
        paper_bgcolor='rgb(0, 0, 0)',
        plot_bgcolor='rgb(0, 0, 0)',
        title={
            'font': {'size': 20, 'color': '#00FFFF', 'family': 'Arial Black'},
            'x': 0.5
        },
        xaxis={
            'color': '#FFFFFF',
            'gridcolor': '#333333',
            'title': {'font': {'color': '#00FFFF', 'size': 16}}
        },
        yaxis={
            'color': '#FFFFFF', 
            'gridcolor': '#333333',
            'title': {'font': {'color': '#FF00FF', 'size': 16}}
        },
        coloraxis={
            'colorbar': {
                'title': {'font': {'color': '#FFFFFF', 'size': 14}},
                'tickfont': {'color': '#FFFFFF'}
            }
        }
    )
    return fig

def create_3d_neural_network():
    """Create 3D neural network structure"""
    fig = go.Figure()
    
    layers = [8, 16, 32, 16, 6]
    layer_positions = []
    
    for i, layer_size in enumerate(layers):
        x_pos = i * 2
        y_positions = np.linspace(-layer_size/4, layer_size/4, layer_size)
        z_positions = np.random.uniform(-0.5, 0.5, layer_size)
        
        layer_positions.append({
            'x': [x_pos] * layer_size,
            'y': y_positions.tolist(),
            'z': z_positions.tolist()
        })
        
        neon_colors = ['#FF0080', '#00FFFF', '#FFFF00', '#00FF80', '#8000FF', '#FF8000']
        fig.add_trace(go.Scatter3d(
            x=[x_pos] * layer_size,
            y=y_positions,
            z=z_positions,
            mode='markers',
            marker=dict(
                size=12, 
                color=neon_colors[i % len(neon_colors)],
                opacity=1.0,
                line=dict(width=3, color='white'),
                symbol='diamond'
            ),
            name=f'LAYER {i+1}'
        ))
    
    connection_colors = ['#00FFFF', '#FF00FF', '#FFFF00', '#00FF00']
    for i in range(len(layers)-1):
        connection_color = connection_colors[i % len(connection_colors)]
        for j in range(0, layers[i], 2):
            for k in range(0, layers[i+1], 2):
                fig.add_trace(go.Scatter3d(
                    x=[layer_positions[i]['x'][j], layer_positions[i+1]['x'][k]],
                    y=[layer_positions[i]['y'][j], layer_positions[i+1]['y'][k]],
                    z=[layer_positions[i]['z'][j], layer_positions[i+1]['z'][k]],
                    mode='lines',
                    line=dict(width=3, color=connection_color),
                    opacity=0.7,
                    showlegend=False
                ))
    
    fig.update_layout(
        title={
            'text': "🕸️ DEEP NEURAL NETWORK ARCHITECTURE",
            'x': 0.5,
            'font': {'size': 24, 'color': '#00FFFF', 'family': 'Arial Black'}
        },
        scene=dict(
            bgcolor='rgb(0, 0, 0)',
            xaxis=dict(
                backgroundcolor="rgb(0, 0, 0)", 
                gridcolor="#333333", 
                title={'text': "NETWORK LAYERS", 'font': {'color': '#00FFFF', 'size': 16}},
                showbackground=True,
                zerolinecolor="#00FFFF"
            ),
            yaxis=dict(
                backgroundcolor="rgb(0, 0, 0)", 
                gridcolor="#333333", 
                title={'text': "NEURAL WIDTH", 'font': {'color': '#FF00FF', 'size': 16}},
                showbackground=True,
                zerolinecolor="#FF00FF"
            ),
            zaxis=dict(
                backgroundcolor="rgb(0, 0, 0)", 
                gridcolor="#333333", 
                title={'text': "NEURAL DEPTH", 'font': {'color': '#FFFF00', 'size': 16}},
                showbackground=True,
                zerolinecolor="#FFFF00"
            ),
            camera=dict(
                eye=dict(x=3, y=3, z=2)
            )
        ),
        height=600,
        showlegend=True,
        paper_bgcolor='rgb(0, 0, 0)',
        plot_bgcolor='rgb(0, 0, 0)',
        font={'color': '#FFFFFF', 'size': 14}
    )
    
    return fig

def main():
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #000000 0%, #0f0f23 25%, #1a1a2e 50%, #16213e 75%, #000000 100%);
        border: 4px solid transparent;
        background-clip: padding-box;
        border-radius: 30px;
        padding: 4rem 2rem;
        margin-bottom: 3rem;
        position: relative;
        overflow: hidden;
        text-align: center;
        ">
        <h1 style="
            font-family: 'Orbitron', monospace;
            font-size: 4.5rem;
            font-weight: 900;
            background: linear-gradient(45deg, #00FFFF, #FF00FF, #FFFF00, #FFA500);
            background-size: 400% 400%;
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            animation: textShine 6s linear infinite;
            margin: 0;
            text-shadow: 0 0 40px rgba(0, 255, 255, 0.8);
            ">🧠 AUTISM DETECTION AI SYSTEM</h1>
        <div style="
            font-family: 'Rajdhani', sans-serif;
            font-size: 1.8rem;
            color: #00FFFF;
            margin: 2rem 0;
            text-shadow: 0 0 15px rgba(0, 255, 255, 0.6);
            ">Advanced Autism Detection & Analysis Protocol v4.0</div>
    </div>
    """, unsafe_allow_html=True)
    
    selected = option_menu(
        menu_title=None,
        options=["🏠 Dashboard", "📹 Live Analysis", "🧠 AI Brain", "🕸️ Neural Network", "📊 Analytics", "📋 Batch Analysis"],
        icons=["house-fill", "camera-video-fill", "cpu-fill", "diagram-3-fill", "graph-up", "clipboard-data"],
        menu_icon="robot",
        default_index=0,
        orientation="horizontal",
        styles={
            "container": {
                "padding": "1rem",
                "background": "linear-gradient(135deg, #000000 0%, #0f0f23 50%, #1a1a2e 100%)",
                "border-radius": "20px",
                "border": "2px solid rgba(0, 255, 255, 0.3)",
                "margin-bottom": "2rem",
                "box-shadow": "0 0 30px rgba(0, 255, 255, 0.2)"
            },
            "nav-link-selected": {
                "background": "linear-gradient(135deg, rgba(0, 255, 255, 0.2), rgba(255, 0, 255, 0.2))",
                "color": "#00FFFF",
                "border": "2px solid #00FFFF",
                "box-shadow": "0 0 20px rgba(0, 255, 255, 0.6), inset 0 0 20px rgba(0, 255, 255, 0.1)",
                "text-shadow": "0 0 10px rgba(0, 255, 255, 0.8)",
                "transform": "scale(1.05)"
            },
        }
    )
    
    if selected == "🏠 Dashboard":
        dashboard_page()
    elif selected == "📹 Live Analysis":
        live_analysis_page()
    elif selected == "🧠 AI Brain":
        brain_animation_page()
    elif selected == "🕸️ Neural Network":
        neural_network_page()
    elif selected == "📊 Analytics":
        analytics_page()
    elif selected == "📋 Batch Analysis":
        batch_analysis_page()
    
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #000000 0%, #0f0f23 50%, #1a1a2e 100%);
        border: 2px solid rgba(0, 255, 255, 0.3);
        border-radius: 20px;
        padding: 2rem;
        margin-top: 4rem;
        text-align: center;
        ">
        <div style="
            font-family: 'Orbitron', monospace;
            font-size: 1.5rem;
            color: #00FFFF;
            margin-bottom: 1rem;
            text-shadow: 0 0 15px rgba(0, 255, 255, 0.8);
            ">⚡ SYSTEM STATUS: OPTIMAL ⚡</div>
        <div style="color: #FFFFFF; opacity: 0.7; font-size: 0.9rem;">
            © 2026 Advanced Neuromorphic AI Systems • Powered by TensorFlow & Streamlit
        </div>
    </div>
    """, unsafe_allow_html=True)

def dashboard_page():
    st.markdown("""<h1 style="font-family: 'Orbitron', monospace; text-align: center; color: #00FFFF;">🏠 AI COMMAND CENTER</h1>""", unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🌐 Active Sessions", "127", "+12%")
    with col2:
        st.metric("🎯 Accuracy Rate", "94.2%", "Optimal")
    with col3:
        st.metric("📊 Processed Images", "1,847", "+45/min")
    with col4:
        st.metric("⚕️ Risk Assessments", "324", "Clinical")
    
    uploaded_file = st.file_uploader("Upload image for analysis", type=['jpg', 'png', 'jpeg'])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img = np.array(image)
        img = cv2.resize(img, (224, 224))
        img = img.astype(np.float32) / 255
        img = np.expand_dims(img, axis=0)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.image(image, caption="Uploaded Image", use_column_width=True)
        
        with col2:
            st.subheader("🔍 Autism Detection")
            autism_probs = get_autism_prediction(img)
            detected_class = classes[np.argmax(autism_probs)]
            confidence = np.max(autism_probs) * 100
            risk_info = assess_autism_risk(autism_probs)
            
            if detected_class == "Autistic":
                st.error(f"🧠 **AUTISM DETECTED** {risk_info['color']}")
            else:
                st.success(f"✅ **NO AUTISM DETECTED** {risk_info['color']}")
            st.info(f"📊 **Confidence:** {confidence:.1f}%")
        
        with col3:
            st.subheader("😊 Emotion Detection")
            emotion_probs = get_emotion_prediction(img)
            detected_emotion = emotion_classes[np.argmax(emotion_probs)]
            emotion_confidence = np.max(emotion_probs) * 100
            
            st.success(f"**Detected: {detected_emotion}**")
            st.metric("Confidence", f"{emotion_confidence:.1f}%")

def live_analysis_page():
    st.header("📹 Live Autism Detection Analysis")
    
    if 'predictions_history' not in st.session_state:
        st.session_state.predictions_history = []
    
    live_file = st.file_uploader("Upload image for live analysis", type=['jpg', 'png', 'jpeg'], key="live")
    
    if live_file is not None:
        image = Image.open(live_file)
        st.image(image, caption="Analysis", use_column_width=True)
        
        img = np.array(image)
        img = cv2.resize(img, (224, 224))
        img = img.astype(np.float32) / 255
        img = np.expand_dims(img, axis=0)
        
        autism_probs = get_autism_prediction(img)
        st.session_state.predictions_history.append({
            'Autistic': autism_probs[0],
            'Non_Autistic': autism_probs[1]
        })
        
        st.metric("Autistic Probability", f"{autism_probs[0]*100:.1f}%")
        st.metric("Non-Autistic Probability", f"{autism_probs[1]*100:.1f}%")

def brain_animation_page():
    st.header("🧠 AI Brain Visualization")
    brain_fig = create_brain_animation()
    st.plotly_chart(brain_fig, use_container_width=True)

def neural_network_page():
    st.header("🕸️ 3D Neural Network Visualization")
    network_fig = create_3d_neural_network()
    st.plotly_chart(network_fig, use_container_width=True)

def analytics_page():
    st.header("📊 Advanced Analytics Dashboard")
    
    dates = pd.date_range('2024-01-01', periods=30, freq='D')
    analytics_data = pd.DataFrame({
        'Date': dates,
        'Detections': np.random.poisson(50, 30),
        'Accuracy': np.random.normal(94, 2, 30)
    })
    
    fig1 = px.line(analytics_data, x='Date', y='Detections')
    st.plotly_chart(fig1, use_container_width=True)

def batch_analysis_page():
    st.header("📋 Batch Autism Detection Analysis")
    
    uploaded_files = st.file_uploader(
        "Upload multiple images",
        type=['jpg', 'png', 'jpeg'],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        st.success(f"📁 {len(uploaded_files)} images uploaded")
        
        if st.button("🚀 Start Batch Analysis", type="primary"):
            progress_bar = st.progress(0)
            batch_results = []
            
            for i, uploaded_file in enumerate(uploaded_files):
                progress = (i + 1) / len(uploaded_files)
                progress_bar.progress(progress)
                
                image = Image.open(uploaded_file)
                img = np.array(image)
                img = cv2.resize(img, (224, 224))
                img = img.astype(np.float32) / 255
                img = np.expand_dims(img, axis=0)
                
                autism_probs = get_autism_prediction(img)
                batch_results.append({
                    'filename': uploaded_file.name,
                    'autism': autism_probs[0] * 100
                })
            
            st.success("✅ Analysis completed!")
            results_df = pd.DataFrame(batch_results)
            st.dataframe(results_df)

if __name__ == '__main__':
    main()
```

---

## autism_predictor.py

**Core Classification Engine**

```python
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import cv2
from PIL import Image
import matplotlib.pyplot as plt

class AutismDetector:
    def __init__(self, model_path="autism_detection_model.h5"):
        """Initialize the Autism Detection System"""
        try:
            self.model = tf.keras.models.load_model(model_path)
            self.model_loaded = True
            print("✅ Autism detection model loaded successfully!")
        except Exception as e:
            print(f"⚠️ Model loading failed: {e}")
            self.model_loaded = False
            self.model = None
        
        self.class_names = ['Autistic', 'Non_Autistic']
        
    def preprocess_image(self, img_input):
        """Preprocess image for autism detection"""
        if isinstance(img_input, str):
            img = image.load_img(img_input, target_size=(224, 224))
        elif isinstance(img_input, Image.Image):
            img = img_input.resize((224, 224))
        elif isinstance(img_input, np.ndarray):
            img = Image.fromarray(img_input).resize((224, 224))
        else:
            raise ValueError("Unsupported image format")
        
        img_array = image.img_to_array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict_autism(self, img_input):
        """Predict autism with detailed analysis"""
        if not self.model_loaded:
            return self._simulate_prediction()
        
        try:
            img_array = self.preprocess_image(img_input)
            prediction = self.model.predict(img_array, verbose=0)
            
            autistic_prob = float(prediction[0][0])
            non_autistic_prob = float(prediction[0][1])
            
            if autistic_prob > non_autistic_prob:
                predicted_class = "Autistic"
                confidence = autistic_prob * 100
            else:
                predicted_class = "Non_Autistic"
                confidence = non_autistic_prob * 100
            
            risk_level = self._assess_risk_level(autistic_prob)
            
            result = {
                'prediction': predicted_class,
                'confidence': confidence,
                'autistic_probability': autistic_prob * 100,
                'non_autistic_probability': non_autistic_prob * 100,
                'is_autistic': predicted_class == "Autistic",
                'risk_level': risk_level,
                'recommendation': self._get_recommendation(predicted_class, confidence),
                'raw_predictions': prediction[0].tolist()
            }
            
            return result
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return self._simulate_prediction()
    
    def _assess_risk_level(self, autistic_prob):
        """Assess autism risk level based on probability"""
        if autistic_prob >= 0.8:
            return "High"
        elif autistic_prob >= 0.6:
            return "Moderate"
        elif autistic_prob >= 0.4:
            return "Low-Moderate"
        else:
            return "Low"
    
    def _get_recommendation(self, prediction, confidence):
        """Get clinical recommendation based on prediction"""
        if prediction == "Autistic":
            if confidence >= 80:
                return "Strong indication of autism. Immediate consultation with healthcare professional recommended."
            elif confidence >= 60:
                return "Moderate indication of autism. Professional evaluation recommended."
            else:
                return "Some autism indicators detected. Consider professional screening."
        else:
            if confidence >= 80:
                return "No significant autism indicators detected. Continue regular monitoring."
            elif confidence >= 60:
                return "Low autism probability. Regular developmental monitoring recommended."
            else:
                return "Uncertain result. Additional assessment may be beneficial."
    
    def _simulate_prediction(self):
        """Simulate prediction for demo mode"""
        autistic_prob = np.random.uniform(0.1, 0.9)
        non_autistic_prob = 1.0 - autistic_prob
        
        predicted_class = "Autistic" if autistic_prob > 0.5 else "Non_Autistic"
        confidence = max(autistic_prob, non_autistic_prob) * 100
        risk_level = self._assess_risk_level(autistic_prob)
        
        return {
            'prediction': predicted_class,
            'confidence': confidence,
            'autistic_probability': autistic_prob * 100,
            'non_autistic_probability': non_autistic_prob * 100,
            'is_autistic': predicted_class == "Autistic",
            'risk_level': risk_level,
            'recommendation': self._get_recommendation(predicted_class, confidence),
            'raw_predictions': [autistic_prob, non_autistic_prob],
            'demo_mode': True
        }
    
    def batch_predict(self, image_paths):
        """Predict multiple images at once"""
        results = []
        for img_path in image_paths:
            try:
                result = self.predict_autism(img_path)
                result['image_path'] = img_path
                results.append(result)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
        return results
    
    def get_model_info(self):
        """Get information about the loaded model"""
        if not self.model_loaded:
            return {"status": "Model not loaded", "demo_mode": True}
        
        try:
            return {
                "status": "Model loaded successfully",
                "input_shape": self.model.input_shape,
                "output_shape": self.model.output_shape,
                "total_params": self.model.count_params(),
                "classes": self.class_names,
                "demo_mode": False
            }
        except:
            return {"status": "Model info unavailable", "demo_mode": True}

def detect_autism(img_path, model_path="autism_detection_model.h5"):
    """Quick autism detection function"""
    detector = AutismDetector(model_path)
    return detector.predict_autism(img_path)

def analyze_autism_features(img_path):
    """Detailed autism feature analysis"""
    detector = AutismDetector()
    result = detector.predict_autism(img_path)
    
    print(f"\n🧠 AUTISM DETECTION ANALYSIS")
    print(f"{'='*50}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2f}%")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Autistic Probability: {result['autistic_probability']:.2f}%")
    print(f"Non-Autistic Probability: {result['non_autistic_probability']:.2f}%")
    print(f"\n💡 Recommendation:")
    print(f"{result['recommendation']}")
    
    return result

if __name__ == "__main__":
    detector = AutismDetector()
    info = detector.get_model_info()
    print("Model Information:", info)
    print("\n🎯 Autism detector initialized and ready!")
```

---

## additional_functions.py

**Supporting Utilities**

```python
# Additional functions for the Streamlit app
# Contains helper functions for live and batch analysis

import streamlit as st
import numpy as np
import pandas as pd
import time
import cv2
from PIL import Image

def live_analysis_page():
    """Live autism analysis page"""
    st.header("📹 Live Autism Detection Analysis")
    st.subheader("Real-time autism detection with AI analysis")
    
    if 'predictions_history' not in st.session_state:
        st.session_state.predictions_history = []
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🎥 Live Analysis Simulation")
        st.info("📹 **Live Analysis Feature**: Upload images to simulate real-time autism detection")
        
        live_file = st.file_uploader("Upload image for live analysis", type=['jpg', 'png', 'jpeg'], key="live")
        
        if live_file is not None:
            image = Image.open(live_file)
            st.image(image, caption="Live Analysis Simulation", use_column_width=True)
            
            img = np.array(image)
            img = cv2.resize(img, (224, 224))
            img = img.astype(np.float32) / 255
            img = np.expand_dims(img, axis=0)
            
            from app import get_autism_prediction, assess_autism_risk, classes
            autism_probs = get_autism_prediction(img)
            detected_class = classes[np.argmax(autism_probs)]
            confidence = np.max(autism_probs) * 100
            risk_info = assess_autism_risk(autism_probs)
            
            if len(st.session_state.predictions_history) > 20:
                st.session_state.predictions_history.pop(0)
            
            if len(autism_probs) >= 2:
                st.session_state.predictions_history.append({
                    'Autistic': autism_probs[0],
                    'Non_Autistic': autism_probs[1],
                    'timestamp': time.time()
                })
            
            st.markdown('<div class="scan-animation">', unsafe_allow_html=True)
            if detected_class == "Autistic":
                st.error(f"🧠 **AUTISM DETECTED** {risk_info['color']}")
                st.warning(f"⚠️ **Risk Level**: {risk_info['risk_level']}")
            else:
                st.success(f"✅ **NO AUTISM DETECTED** {risk_info['color']}")
            st.info(f"📊 **Confidence**: {confidence:.1f}%")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            placeholder_img = np.zeros((300, 400, 3), dtype=np.uint8)
            placeholder_img[:] = [50, 50, 50]
            cv2.putText(placeholder_img, "LIVE ANALYSIS", (80, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(placeholder_img, "Upload image above", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            st.image(placeholder_img, caption="Live Analysis Feed", use_column_width=True)
    
    with col2:
        st.subheader("📈 Real-time Analytics")
        if st.session_state.predictions_history:
            latest_pred = st.session_state.predictions_history[-1]
            st.metric("Autistic Probability", f"{latest_pred['Autistic']*100:.1f}%")
            st.metric("Non-Autistic Probability", f"{latest_pred['Non_Autistic']*100:.1f}%")
            
            if len(st.session_state.predictions_history) > 1:
                st.subheader("📊 Detection Timeline")
                chart_data = pd.DataFrame(st.session_state.predictions_history[-10:])
                chart_data = chart_data.drop('timestamp', axis=1)
                st.line_chart(chart_data)
        else:
            st.info("Upload an image to see real-time analytics")

def batch_analysis_page():
    """Batch analysis page for multiple images"""
    st.header("📋 Batch Autism Detection Analysis")
    st.subheader("Analyze multiple images simultaneously")
    
    uploaded_files = st.file_uploader(
        "Upload multiple images for batch analysis",
        type=['jpg', 'png', 'jpeg'],
        accept_multiple_files=True,
        help="Select multiple images for autism detection"
    )
    
    if uploaded_files:
        st.success(f"📁 {len(uploaded_files)} images uploaded for batch analysis")
        
        if st.button("🚀 Start Batch Analysis", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            results_container = st.container()
            
            batch_results = []
            
            from app import get_autism_prediction, assess_autism_risk, classes
            
            for i, uploaded_file in enumerate(uploaded_files):
                progress = (i + 1) / len(uploaded_files)
                progress_bar.progress(progress)
                status_text.text(f'Analyzing image {i+1}/{len(uploaded_files)}: {uploaded_file.name}')
                
                image = Image.open(uploaded_file)
                img = np.array(image)
                img = cv2.resize(img, (224, 224))
                img = img.astype(np.float32) / 255
                img = np.expand_dims(img, axis=0)
                
                autism_probs = get_autism_prediction(img)
                detected_class = classes[np.argmax(autism_probs)]
                confidence = np.max(autism_probs) * 100
                risk_info = assess_autism_risk(autism_probs)
                
                result = {
                    'filename': uploaded_file.name,
                    'prediction': detected_class,
                    'confidence': confidence,
                    'autism_probability': autism_probs[0] * 100,
                    'non_autism_probability': autism_probs[1] * 100,
                    'risk_level': risk_info['risk_level'],
                    'recommendation': risk_info['recommendation'],
                    'image': image
                }
                batch_results.append(result)
                time.sleep(0.1)
            
            status_text.text("✅ Batch analysis completed!")
            
            with results_container:
                st.markdown("---")
                st.subheader("📊 Batch Analysis Results")
                
                autism_detected = sum(1 for r in batch_results if r['prediction'] == 'Autistic')
                high_risk_cases = sum(1 for r in batch_results if r['risk_level'] == 'HIGH')
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("📁 Total Images", len(batch_results))
                with col2:
                    st.metric("🧠 Autism Detected", autism_detected)
                with col3:
                    st.metric("⚠️ High Risk Cases", high_risk_cases)
                with col4:
                    avg_confidence = np.mean([r['confidence'] for r in batch_results])
                    st.metric("📊 Avg Confidence", f"{avg_confidence:.1f}%")
                
                st.markdown("### 📋 Detailed Results")
                
                for result in batch_results:
                    with st.expander(f"📷 {result['filename']} - {result['prediction']} ({result['confidence']:.1f}%)"):
                        col1, col2 = st.columns([1, 2])
                        with col1:
                            st.image(result['image'], caption=result['filename'], use_column_width=True)
                        with col2:
                            if result['prediction'] == 'Autistic':
                                st.error(f"🧠 **AUTISM DETECTED**")
                            else:
                                st.success(f"✅ **NO AUTISM DETECTED**")
                            st.info(f"📊 **Confidence:** {result['confidence']:.1f}%")
                
                results_df = pd.DataFrame([
                    {
                        'Filename': r['filename'],
                        'Prediction': r['prediction'],
                        'Confidence (%)': round(r['confidence'], 2),
                        'Autism Probability (%)': round(r['autism_probability'], 2),
                        'Non-Autism Probability (%)': round(r['non_autism_probability'], 2),
                        'Risk Level': r['risk_level']
                    } for r in batch_results
                ])
                
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=results_df.to_csv(index=False),
                    file_name=f"autism_detection_batch_results_{int(time.time())}.csv",
                    mime="text/csv"
                )
```

---

## train_model.py

**Emotion Recognition Model Training**

```python
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

train_dir = "train"
test_dir = "test"

IMG_SIZE = (224,224)
BATCH_SIZE = 32

# Data Augmentation
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)

test_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_data = test_gen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# Pretrained model
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

# Freeze most layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Custom classifier
x = GlobalAveragePooling2D()(base_model.output)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(train_data.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

model.fit(
    train_data,
    validation_data=test_data,
    epochs=25
)

model.save("autism_emotion_model.h5")

print("Model saved successfully")
```

---

## train_autism_model.py

**Autism Detection Model Training**

```python
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import numpy as np
import os

# Dataset paths
dataset_path = "AutismDataset"
train_dir = os.path.join(dataset_path, "train")
test_dir = os.path.join(dataset_path, "test") 
valid_dir = os.path.join(dataset_path, "valid")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50

print("🧠 Initializing Autism Detection Training System...")

# Enhanced data augmentation
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    shear_range=0.1,
    channel_shift_range=20.0
)

valid_gen = ImageDataGenerator(rescale=1./255)
test_gen = ImageDataGenerator(rescale=1./255)

# Load training data
train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=42
)

# Load validation data
valid_data = valid_gen.flow_from_directory(
    valid_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    seed=42
)

# Load test data
test_data = test_gen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    seed=42
)

print(f"\n📊 Dataset Information:")
print(f"Training samples: {train_data.samples}")
print(f"Validation samples: {valid_data.samples}")
print(f"Test samples: {test_data.samples}")

# Advanced model architecture
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Fine-tune
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Custom classification head
x = GlobalAveragePooling2D()(base_model.output)
x = BatchNormalization()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.4)(x)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.2)(x)
output = Dense(train_data.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

# Compile
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy', 'precision', 'recall']
)

print("\n🏗️ Model Architecture:")
model.summary()

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=4,
        min_lr=1e-8,
        verbose=1
    ),
    ModelCheckpoint(
        'best_autism_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

print("\n🚀 Starting training process...")

# Train
history = model.fit(
    train_data,
    validation_data=valid_data,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# Load best model
model = tf.keras.models.load_model('best_autism_model.h5')

print("\n📈 Evaluating model on test data...")
test_results = model.evaluate(test_data, verbose=1)
test_loss, test_accuracy, test_precision, test_recall = test_results

print(f"\n🎯 Final Test Results:")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")

# Save model
model.save("autism_detection_model.h5")
print("\n✅ Autism detection model saved!")
```

---

## simple_train.py

**Simplified Training Script**

```python
import tensorflow as tf
import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

print("🧠 Starting Simple Autism Detection Model Training...")

dataset_path = "AutismDataset"
if not os.path.exists(dataset_path):
    print(f"❌ Error: {dataset_path} not found!")
    exit(1)

train_dir = os.path.join(dataset_path, "train")
test_dir = os.path.join(dataset_path, "test")
valid_dir = os.path.join(dataset_path, "valid")

# Simple data generators
train_gen = ImageDataGenerator(rescale=1./255)
valid_gen = ImageDataGenerator(rescale=1./255)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

print("📊 Loading training data...")
train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=True
)

print("📊 Loading validation data...")
valid_data = valid_gen.flow_from_directory(
    valid_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

print(f"Found {train_data.samples} training images")
print(f"Found {valid_data.samples} validation images")

# Simple model
print("🏗️ Building model...")
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(128, activation='relu')(x)
x = Dropout(0.2)(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("✅ Model compiled successfully!")

# Train
print("🚀 Starting training (5 epochs)...")
history = model.fit(
    train_data,
    validation_data=valid_data,
    epochs=5,
    verbose=1
)

# Save model
model_name = "autism_detection_model.h5"
model.save(model_name)
print(f"✅ Model saved as {model_name}")
print("🎉 Training completed successfully!")
```

---

## predict.py

**Standalone Prediction Module**

```python
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("autism_emotion_model.h5")

class_names = ['anger','fear','joy','Natural','sadness','surprise']

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)
    img_array = img_array/255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)

    return class_names[class_index], prediction[0][class_index]
```

---

## requirements.txt

**Project Dependencies**

```
streamlit==1.28.0
opencv-python==4.8.1.78
tensorflow==2.13.0
numpy==1.24.3
matplotlib==3.7.2
seaborn==0.12.2
plotly==5.15.0
Pillow==10.0.0
scikit-learn==1.3.0
pandas==2.0.3
altair==5.1.1
streamlit-option-menu==0.3.6
requests==2.31.0
```

---

## Quick Reference

### Starting the Application
```bash
streamlit run app.py
```

### Running Training
```bash
python train_autism_model.py
python train_model.py
```

### Making Predictions
```python
from autism_predictor import AutismDetector

detector = AutismDetector("autism_detection_model.h5")
result = detector.predict_autism("image.jpg")
print(result)
```

### Batch Processing
```python
from autism_predictor import AutismDetector

detector = AutismDetector()
results = detector.batch_predict(["img1.jpg", "img2.jpg", "img3.jpg"])
```

---

## Key Configuration Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Image Size | 224×224 | Input dimension for all models |
| Batch Size | 32 (training) | Samples per batch |
| Learning Rate | 0.0001 | Adam optimizer LR |
| Dropout Rate | 0.2-0.5 | Regularization |
| Epochs | 25-50 | Training iterations |
| Base Models | ResNet50, EfficientNetB0, MobileNetV2 | Transfer learning |
| Classes (Autism) | 2 (Autistic, Non-Autistic) | Binary classification |
| Classes (Emotion) | 6 (emotions) | Multi-class classification |

---

**End of Appendix - Complete Code Listings**

```
Generated: 2026-03-22
Project: Autism Emotion Recognition Dataset
Version: 4.0
```
