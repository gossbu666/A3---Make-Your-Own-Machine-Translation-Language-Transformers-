# A3: Machine Translation (Thai → English)

## Student Information

| | |
|---|---|
| **Name** | Supanut Kompayak |
| **Student ID** | st126055 |
| **Course** | AT82.05 Natural Language Understanding |
| **Assignment** | A3 - Make Your Own Machine Translation Language |

---

## Overview

This project implements a Neural Machine Translation system for translating Thai to English using Sequence-to-Sequence (Seq2Seq) architecture with Attention mechanisms. We experiment with two types of attention: **General Attention** and **Additive Attention**.

---

## Task 1: Dataset Preparation

### 1.1 Dataset Source

| Detail | Information |
|--------|-------------|
| **Name** | SCB-MT-EN-TH-2020 |
| **Authors** | SCB 10X, VISTEC, NECTEC |
| **Source** | [HuggingFace](https://huggingface.co/datasets/scb_mt_enth_2020) |
| **GitHub** | [vistec-AI/dataset-releases](https://github.com/vistec-AI/dataset-releases) |
| **Size** | ~1,000,000 sentence pairs |
| **License** | CC BY-SA 4.0 |

### 1.2 Preprocessing Tools

| Language | Library | Method | Credit |
|----------|---------|--------|--------|
| Thai | [PyThaiNLP](https://pythainlp.github.io/) | `word_tokenize` (newmm engine) | NECTEC |
| English | [spaCy](https://spacy.io/) | `en_core_web_sm` tokenizer | Explosion AI |

### 1.3 Dataset Statistics

| Split | Original Samples | After Filtering (max_len=50) |
|-------|------------------|------------------------------|
| Train | 801,402 | 100,000 (subset used) |
| Validation | 100,173 | ~86,000 |
| Test | 100,177 | ~86,000 |

### 1.4 Sentence Length Distribution

![Sentence Length Distribution](images/sentence_length_distribution.png)

---

## Task 2: Model Architecture

### 2.1 Seq2Seq with Attention

```
┌─────────────────────────────────────────────────────────────┐
│                    Seq2Seq with Attention                   │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Thai Input: "ฉัน รัก คุณ"                                   │
│       ↓                                                     │
│  ┌─────────┐                                                │
│  │ ENCODER │ → Bidirectional GRU                            │
│  └─────────┘                                                │
│       ↓                                                     │
│  ┌───────────┐                                              │
│  │ ATTENTION │ → Focus on relevant source words             │
│  └───────────┘                                              │
│       ↓                                                     │
│  ┌─────────┐                                                │
│  │ DECODER │ → GRU with Attention                           │
│  └─────────┘                                                │
│       ↓                                                     │
│  English Output: "I love you"                               │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 Model Configuration

| Component | Description |
|-----------|-------------|
| **Encoder** | Bidirectional GRU (hidden_dim=512) |
| **Decoder** | GRU with Attention (hidden_dim=512) |
| **Embedding** | 256 dimensions |
| **Dropout** | 0.5 |
| **Optimizer** | Adam (lr=0.001) |

### 2.3 Attention Mechanisms

| Type | Formula | Description |
|------|---------|-------------|
| **General** | $e_i = s^T W h_i$ | Multiplicative attention using bilinear function |
| **Additive** | $e_i = v^T \tanh(W_1 h_i + W_2 s)$ | Feed-forward network with tanh activation |

---

## Task 3: Evaluation & Results

### 3.1 Performance Comparison

| Attention | Train Loss | Train PPL | Val Loss | Val PPL |
|-----------|------------|-----------|----------|---------|
| General | 4.66 | 105.82 | 5.16 | 173.98 |
| **Additive** | **3.99** | **54.48** | **4.73** | **113.67** |

**Best Model:** Additive Attention (Epoch 2)

### 3.2 Training Curves

![Training Curves](images/training_curves.png)

### 3.3 Attention Maps

#### General Attention
![Attention General 1](images/attention_general_1.png)

#### Additive Attention
![Attention Additive 1](images/attention_additive_1.png)

### 3.4 Analysis

#### Key Findings:
1. **Additive Attention outperforms General Attention** across all metrics
2. Both models show signs of overfitting after Epoch 2
3. Additive Attention achieves **35% lower validation perplexity**

#### Why Additive Attention performs better:
- Uses a feed-forward network with non-linear activation (tanh)
- Has more learnable parameters for capturing complex patterns
- Better suited for Thai language's complex grammatical structure

#### Observations:
- Thai sentences tend to be longer after tokenization due to word segmentation
- The model captures basic word alignments but struggles with complex sentences
- Repetition issue observed in some outputs (common in Seq2Seq models)

---

## Task 4: Web Application

### 4.1 Screenshots

#### Main Interface
![Web App Main](screenshots/webapp_main_1.png)

#### Translation Example 1
![Translation Example 1](screenshots/translation_example_1.png)

#### Translation Example 2
![Translation Example 2](screenshots/translation_example_2.png)

### 4.2 Features
- Input box for Thai text
- Real-time translation to English
- Tokenization display (source and target)
- Attention map visualization
- Example sentences for quick testing

### 4.3 How to Run

#### Using Docker (Recommended)
```bash
# Build and run
docker-compose up --build

# Open browser
# http://localhost:5000
```

#### Manual Setup
```bash
# Navigate to app directory
cd app

# Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Run the application
python app.py

# Open browser
# http://localhost:5000
```

### 4.4 API Documentation

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Main web interface |
| POST | `/translate` | Translate Thai to English |
| GET | `/health` | Health check endpoint |

#### POST /translate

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

---

## File Structure

```
A3/
├── README.md                    # This file
├── docker-compose.yml           # Docker compose configuration
├── Dockerfile                   # Docker configuration
├── requirements.txt             # Python dependencies
│
├── app/                         # Web application
│   ├── app.py                   # Flask application
│   ├── model.py                 # Model architecture
│   ├── utils.py                 # Utility functions
│   ├── requirements.txt         # App dependencies
│   ├── vocab.pkl                # Vocabulary file
│   ├── additive_attention_best.pt  # Best model weights
│   ├── README.md                # App documentation
│   ├── templates/
│   │   └── index.html           # Web interface
│   └── static/
│       ├── css/style.css        # Styling
│       └── js/main.js           # Frontend JavaScript
│
├── notebooks/                   # Jupyter notebooks
│   ├── A3 Machine Translation.ipynb  # Main notebook
│   ├── vocab.pkl                # Vocabulary
│   ├── *_attention_best.pt      # Model checkpoints
│   └── results.txt              # Training results
│
├── images/                      # Training visualizations
│   ├── training_curves.png
│   ├── sentence_length_distribution.png
│   ├── attention_general_*.png
│   └── attention_additive_*.png
│
├── screenshots/                 # Web app screenshots
│   ├── webapp_main_*.png
│   └── translation_example_*.png
│
├── data/                        # Data directory
└── models/                      # Model directory
```
---

## 📥 Model Weights Download

Model weights (`.pt` files) are not included in this repository due to GitHub's file size limit (100MB).

### Download from Google Drive:

| File | Description | Size | Download |
|------|-------------|------|----------|
| `additive_attention_best.pt` | Best Additive Attention model | 276 MB | [📥 Download](https://drive.google.com/file/d/1b7axkYEMKS7jO-qZrRA718yVZK4jmQJz/view?usp=drive_link) |
| `general_attention_best.pt` | Best General Attention model | 272 MB | [📥 Download](https://drive.google.com/file/d/1WZA5V6SmsVe62Chql9CuWSFUG-S0hKap/view?usp=drive_link) |
| `vocab.pkl` | Vocabulary file | ~2 MB | [📥 Download](https://drive.google.com/file/d/1LaTfoS0qnlvlR_y-FmxUyrNiUZqMBySq/view?usp=drive_link) |

### Setup Instructions:

After downloading, place the files in the following locations:
```bash
A3/
├── app/
│   ├── additive_attention_best.pt  # ← Place here (for web app)
│   └── vocab.pkl                    # ← Place here
└── notebooks/
    ├── additive_attention_best.pt  # ← Place here (for notebook)
    ├── general_attention_best.pt   # ← Place here
    └── vocab.pkl                    # ← Place here
```

### Quick Setup Commands:
```bash
# After downloading files to ~/Downloads/

# For app
cp ~/Downloads/additive_attention_best.pt app/
cp ~/Downloads/vocab.pkl app/

# For notebooks
cp ~/Downloads/additive_attention_best.pt notebooks/
cp ~/Downloads/general_attention_best.pt notebooks/
cp ~/Downloads/vocab.pkl notebooks/
```


---

## Requirements

### System Requirements
- Python 3.8+
- CUDA 11.0+ (for GPU support)
- Docker (optional)

### Python Dependencies
```
torch>=2.0.0
flask>=3.0.0
flask-cors>=4.0.0
pythainlp>=4.0.0
spacy>=3.0.0
matplotlib>=3.7.0
numpy>=1.24.0
datasets>=2.0.0
sacrebleu>=2.0.0
```

---

## References

1. Bahdanau, D., Cho, K., & Bengio, Y. (2015). [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)

2. Luong, M. T., Pham, H., & Manning, C. D. (2015). [Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025)

3. Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

4. [SCB-MT-EN-TH-2020 Dataset](https://github.com/vistec-AI/dataset-releases) - SCB 10X, VISTEC, NECTEC

5. [PyThaiNLP](https://pythainlp.github.io/) - Thai Natural Language Processing Library

6. [spaCy](https://spacy.io/) - Industrial-Strength Natural Language Processing

7. [An Attentive Survey of Attention Models](https://arxiv.org/abs/1904.02874)

---

## Acknowledgements

- **Dataset:** SCB 10X, VISTEC, NECTEC for the SCB-MT-EN-TH-2020 dataset
- **Thai NLP:** PyThaiNLP team for the excellent Thai tokenization
- **Course:** AT82.05 Natural Language Understanding, Asian Institute of Technology

---

## Author

**Supanut Kompayak** (st126055)  
Master's Student  
Asian Institute of Technology  
2026