# Thai to English Neural Machine Translation using Seq2Seq with Attention
#
# Author: Supanut Kompayak
# Student ID: st126055
# Course: AT82.05 Natural Language Understanding
# Assignment: A3 - Machine Translation

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import torch

from utils import (
    load_vocabulary, 
    load_model, 
    translate_sentence,
    create_attention_plot_base64
)

# =============================================================================
# CONFIGURATION
# =============================================================================

# Paths to model files
VOCAB_PATH = "vocab.pkl"
MODEL_PATH = "additive_attention_best.pt"  # Change to best model after training
ATTENTION_TYPE = "additive"  # "general" or "additive"

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =============================================================================
# INITIALIZE FLASK APP
# =============================================================================

app = Flask(__name__)
CORS(app)  # Enable CORS for API calls

# =============================================================================
# LOAD MODEL AND VOCABULARY
# =============================================================================

print("=" * 50)
print("Loading Thai-English Translation Model")
print("=" * 50)

print(f"Device: {DEVICE}")
print(f"Attention Type: {ATTENTION_TYPE}")

print("Loading vocabulary...")
src_vocab, tgt_vocab = load_vocabulary(VOCAB_PATH)
print(f"  Source vocab size: {len(src_vocab):,}")
print(f"  Target vocab size: {len(tgt_vocab):,}")

print("Loading model...")
model = load_model(
    model_path=MODEL_PATH,
    src_vocab_size=len(src_vocab),
    tgt_vocab_size=len(tgt_vocab),
    attention_type=ATTENTION_TYPE,
    device=DEVICE
)
print("Model loaded successfully!")
print("=" * 50)

# =============================================================================
# ROUTES
# =============================================================================

@app.route('/')
def index():
    """Render main page."""
    return render_template('index.html', attention_type=ATTENTION_TYPE.capitalize())


@app.route('/translate', methods=['POST'])
def translate():
    """
    API endpoint for translation.
    
    Request JSON:
        {"text": "Thai text to translate"}
        
    Response JSON:
        {
            "success": true,
            "translation": "English translation",
            "source_tokens": ["token1", "token2", ...],
            "target_tokens": ["token1", "token2", ...],
            "attention_image": "base64 encoded image"
        }
    """
    try:
        # Get input text
        data = request.get_json()
        thai_text = data.get('text', '').strip()
        
        if not thai_text:
            return jsonify({
                'success': False,
                'error': 'Please enter Thai text to translate.'
            })
        
        # Perform translation
        translation, src_tokens, pred_tokens, attentions = translate_sentence(
            model, thai_text, src_vocab, tgt_vocab, DEVICE
        )
        
        # Generate attention visualization
        attention_image = create_attention_plot_base64(src_tokens, pred_tokens, attentions)
        
        return jsonify({
            'success': True,
            'translation': translation,
            'source_tokens': src_tokens,
            'target_tokens': pred_tokens,
            'attention_image': attention_image
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(DEVICE),
        'attention_type': ATTENTION_TYPE
    })


# =============================================================================
# RUN APPLICATION
# =============================================================================

if __name__ == '__main__':
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False  # Set to True for development
    )