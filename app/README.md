# Thai → English Machine Translation Web Application

## Overview

This Flask web application provides neural machine translation from Thai to English using a Sequence-to-Sequence model with Attention mechanism.

## Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                    Web Application Flow                      │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  User Input (Thai) → Flask API → Seq2Seq Model → Response   │
│       ↓                              ↓              ↓       │
│  "สวัสดีครับ"              [Encoder+Attention+Decoder]      │
│                                      ↓                      │
│                              "Hello" + Attention Map        │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Model Details

| Component | Description |
|-----------|-------------|
| **Encoder** | Bidirectional GRU (hidden_dim=512) |
| **Attention** | General / Additive Attention |
| **Decoder** | GRU with Attention (hidden_dim=512) |
| **Embedding** | 256 dimensions |

## Installation
```bash
# 1. Navigate to app directory
cd app

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download spaCy model
python -m spacy download en_core_web_sm

# 4. Ensure model files are present:
#    - vocab.pkl
#    - general_attention_best.pt (or additive_attention_best.pt)
```

## Usage
```bash
# Run the application
python app.py

# Server will start at http://localhost:5000
```

## API Endpoints

### GET `/`
Returns the main web interface.

### POST `/translate`
Translates Thai text to English.

**Request:**
```json
{
    "text": "สวัสดีครับ"
}
```

**Response:**
```json
{
    "success": true,
    "translation": "hello",
    "source_tokens": ["สวัสดี", "ครับ"],
    "target_tokens": ["hello"],
    "attention_image": "base64_encoded_png..."
}
```

### GET `/health`
Health check endpoint for monitoring.

## File Structure
```
app/
├── app.py              # Flask application
├── model.py            # Model architecture
├── utils.py            # Helper functions
├── requirements.txt    # Dependencies
├── vocab.pkl           # Vocabulary
├── *_best.pt           # Trained model weights
├── templates/
│   └── index.html      # Web interface
├── static/
│   ├── css/style.css   # Styling
│   └── js/main.js      # Frontend logic
└── README.md           # This file
```

## Credits

- **Dataset:** SCB-MT-EN-TH-2020 (SCB 10X, VISTEC, NECTEC)
- **Thai Tokenization:** PyThaiNLP (newmm engine)
- **English Tokenization:** spaCy (en_core_web_sm)
- **Framework:** Flask, PyTorch

## Author

- **Name:** Supanut Kompayak
- **Student ID:** st126055
- **Course:** AT82.05 Natural Language Understanding
- **Assignment:** A3 - Machine Translation
`