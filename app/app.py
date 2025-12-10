import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
import tf_keras as keras
from PIL import Image

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-card {
        background: linear-gradient(135deg, #3498db 0%, #2980b9 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: #ffffff;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .prediction-card h1, .prediction-card h2, .prediction-card p {
        color: #ffffff !important;
    }
    .severity-healthy { color: #2ecc71; font-weight: bold; }
    .severity-doubtful { color: #f39c12; font-weight: bold; }
    .severity-minimal { color: #e67e22; font-weight: bold; }
    .severity-moderate { color: #e74c3c; font-weight: bold; }
    .severity-severe { color: #c0392b; font-weight: bold; }
    .stMetric {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #3498db;
    }
</style>
""", unsafe_allow_html=True)


def make_gradcam_heatmap(grad_model, img_array, pred_index=None):
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()


def save_and_display_gradcam(img, heatmap, alpha=0.4):
    heatmap = np.uint8(255 * heatmap)

    # Use matplotlib.colormaps[name] instead of deprecated cm.get_cmap
    jet = plt.cm.jet

    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]

    jet_heatmap = keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = keras.preprocessing.image.img_to_array(jet_heatmap)

    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = keras.preprocessing.image.array_to_img(
        superimposed_img
    )

    return superimposed_img


def get_severity_color(severity):
    colors = {
        "Healthy": "#2ecc71",
        "Doubtful": "#f39c12",
        "Minimal": "#e67e22",
        "Moderate": "#e74c3c",
        "Severe": "#c0392b"
    }
    return colors.get(severity, "#95a5a6")


# Page configuration
st.set_page_config(
    page_title="Knee Osteoarthritis Analysis",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'y_pred' not in st.session_state:
    st.session_state.y_pred = None
if 'img_array' not in st.session_state:
    st.session_state.img_array = None
if 'img' not in st.session_state:
    st.session_state.img = None

class_names = ["Healthy", "Doubtful", "Minimal", "Moderate", "Severe"]

# Load model (cached)
@st.cache_resource
def load_model():
    model = keras.models.load_model("./src/models/model_Xception_ft.hdf5", compile=False)
    
    # Grad-CAM model
    grad_model = keras.models.clone_model(model)
    grad_model.set_weights(model.get_weights())
    grad_model.layers[-1].activation = None
    grad_model = keras.models.Model(
        inputs=[grad_model.inputs],
        outputs=[
            grad_model.get_layer("global_average_pooling2d_1").input,
            grad_model.output,
        ],
    )
    return model, grad_model

model, grad_model = load_model()
target_size = (224, 224)

# Sidebar
with st.sidebar:
    st.markdown("# Computing for Medicine")
    st.markdown("---")
    st.markdown("### Upload X-Ray Image")
    uploaded_file = st.file_uploader(
        "Choose an X-ray image file",
        type=['png', 'jpg', 'jpeg'],
        help="Upload a knee X-ray image for analysis"
    )
    
    st.markdown("---")
    with st.expander("About KL Score Classification"):
        st.markdown("""
        This application uses deep learning to classify knee osteoarthritis severity based on X-ray images using the KL (Kellgren-Lawrence) scoring system.
        
        **KL Score Severity Levels:**
        
        - **Healthy (Grade 0)**: No signs of osteoarthritis
        - **Doubtful (Grade 1)**: Possible narrowing of joint space
        - **Minimal (Grade 2)**: Definite narrowing of joint space
        - **Moderate (Grade 3)**: Moderate narrowing with some bone spurs
        - **Severe (Grade 4)**: Severe narrowing, large bone spurs, and bone deformity
        """)

# Main content
st.markdown('<h1 class="main-header">Knee Osteoarthritis Severity Analysis</h1>', unsafe_allow_html=True)

if uploaded_file is not None:
    # Process image
    img = keras.preprocessing.image.load_img(
        uploaded_file, target_size=target_size
    )
    img_array_original = keras.preprocessing.image.img_to_array(img)
    img_aux = img_array_original.copy()
    
    # Display uploaded image
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Input X-Ray Image")
        st.image(uploaded_file, use_container_width=True)
        
        # Predict button
        if st.button(
            "Analyze Knee Osteoarthritis",
            type="primary",
            use_container_width=True,
            help="Click to analyze the uploaded X-ray image"
        ):
            with st.spinner("Analyzing image... Please wait..."):
                img_array = np.expand_dims(img_aux, axis=0)
                img_array = np.float32(img_array)
                img_array = keras.applications.xception.preprocess_input(img_array)
                
                y_pred = model.predict(img_array, verbose=0)
                y_pred = 100 * y_pred[0]
                
                st.session_state.y_pred = y_pred
                st.session_state.img_array = img_array
                st.session_state.img = img_array_original
                
                st.rerun()
    
    # Display results if prediction exists
    if st.session_state.y_pred is not None:
        y_pred = st.session_state.y_pred
        img_array = st.session_state.img_array
        img = st.session_state.img
        
        probability = np.amax(y_pred)
        predicted_class_idx = np.argmax(y_pred)
        predicted_class = class_names[predicted_class_idx]
        
        with col2:
            st.markdown("### Explainability (Grad-CAM)")
            heatmap = make_gradcam_heatmap(grad_model, img_array)
            image = save_and_display_gradcam(img, heatmap)
            st.image(image, use_container_width=True)
            st.caption("Heatmap showing areas most influential in the prediction")
        
        # Prediction results
        st.markdown("---")
        
        # Main prediction card
        severity_color = get_severity_color(predicted_class)
        st.markdown(f"""
        <div class="prediction-card">
            <h2 style="margin: 0; font-size: 1.5rem; color: #ffffff;">Predicted Severity</h2>
            <h1 style="margin: 0.5rem 0; font-size: 3rem; color: #ffffff; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);">{predicted_class}</h1>
            <p style="margin: 0; font-size: 1.2rem; color: #ffffff;">Confidence: <strong>{probability:.2f}%</strong></p>
        </div>
        """, unsafe_allow_html=True)
        
        # Detailed probability breakdown
        st.markdown("### Detailed Probability Analysis")
        
        col3, col4 = st.columns([2, 1])
        
        with col3:
            # Enhanced bar chart
            fig, ax = plt.subplots(figsize=(10, 6))
            colors_list = [get_severity_color(name) for name in class_names]
            bars = ax.barh(class_names, y_pred, color=colors_list, height=0.6, align="center")
            
            # Add value labels
            for i, (name, prob) in enumerate(zip(class_names, y_pred)):
                ax.text(prob + 1, i, f"{prob:.2f}%", 
                       va='center', fontsize=11, fontweight='bold')
            
            # Highlight predicted class
            bars[predicted_class_idx].set_edgecolor('black')
            bars[predicted_class_idx].set_linewidth(3)
            
            ax.set_xlabel('Probability (%)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Severity Grade', fontsize=12, fontweight='bold')
            ax.set_title('Probability Distribution Across Severity Levels', 
                        fontsize=14, fontweight='bold', pad=20)
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            ax.set_xlim([0, max(100, max(y_pred) * 1.2)])
            ax.set_xticks(range(0, 101, 20))
            
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
        
        with col4:
            st.markdown("#### Probability Breakdown")
            for i, (name, prob) in enumerate(zip(class_names, y_pred)):
                is_predicted = (i == predicted_class_idx)
                marker = "✓" if is_predicted else ""
                color = get_severity_color(name)
                
                st.markdown(f"""
                <div style="padding: 0.5rem; margin: 0.3rem 0; 
                           background-color: {'#e8f5e9' if is_predicted else '#f5f5f5'};
                           border-left: 4px solid {color};
                           border-radius: 4px;">
                    <strong style="color: #000000;">{marker} {name}</strong><br>
                    <span style="color: {color}; font-size: 1.1rem;">{prob:.2f}%</span>
                </div>
                """, unsafe_allow_html=True)
