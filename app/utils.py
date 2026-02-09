# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

import pickle
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from collections import Counter

from pythainlp.tokenize import word_tokenize
import spacy

# --- Load spaCy model ---
try:
    spacy_en = spacy.load("en_core_web_sm")
except:
    import os
    os.system("python -m spacy download en_core_web_sm")
    spacy_en = spacy.load("en_core_web_sm")


# =============================================================================
# VOCABULARY CLASS
# =============================================================================

class Vocabulary:
    """Vocabulary class to convert between tokens and indices."""
    
    PAD_TOKEN = "<pad>"
    SOS_TOKEN = "<sos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"
    
    def __init__(self):
        self.token2idx = {
            self.PAD_TOKEN: 0,
            self.SOS_TOKEN: 1,
            self.EOS_TOKEN: 2,
            self.UNK_TOKEN: 3
        }
        self.idx2token = {v: k for k, v in self.token2idx.items()}
        self.freq = Counter()
    
    def __len__(self):
        return len(self.token2idx)
    
    def add_token(self, token):
        self.freq[token] += 1
        if token not in self.token2idx:
            idx = len(self.token2idx)
            self.token2idx[token] = idx
            self.idx2token[idx] = token
    
    def lookup(self, token):
        return self.token2idx.get(token, self.token2idx[self.UNK_TOKEN])
    
    def reverse_lookup(self, idx):
        return self.idx2token.get(idx, self.UNK_TOKEN)
    
    def encode(self, tokens, add_sos=False, add_eos=False):
        indices = []
        if add_sos:
            indices.append(self.token2idx[self.SOS_TOKEN])
        indices.extend([self.lookup(token) for token in tokens])
        if add_eos:
            indices.append(self.token2idx[self.EOS_TOKEN])
        return indices
    
    def decode(self, indices, remove_special=True):
        tokens = []
        special = {self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN}
        
        for idx in indices:
            token = self.reverse_lookup(idx)
            if remove_special and token in special:
                continue
            if token == self.EOS_TOKEN:
                break
            tokens.append(token)
        
        return tokens


# =============================================================================
# REGISTER VOCABULARY TO __main__ FOR PICKLE
# =============================================================================
import __main__
__main__.Vocabulary = Vocabulary


# =============================================================================
# TOKENIZATION FUNCTIONS
# =============================================================================

def tokenize_th(text):
    """Tokenize Thai text using PyThaiNLP."""
    text = text.strip()
    return word_tokenize(text, engine="newmm", keep_whitespace=False)


def tokenize_en(text):
    """Tokenize English text using spaCy."""
    text = text.strip()
    return [tok.text.lower() for tok in spacy_en.tokenizer(text)]


# =============================================================================
# MODEL LOADING FUNCTIONS
# =============================================================================

def load_vocabulary(vocab_path):
    """Load vocabulary from pickle file."""
    with open(vocab_path, 'rb') as f:
        vocab_data = pickle.load(f)
    return vocab_data['src_vocab'], vocab_data['tgt_vocab']


def load_model(model_path, src_vocab_size, tgt_vocab_size, attention_type, device):
    """Load trained model from checkpoint."""
    from model import Encoder, Decoder, Seq2Seq, GeneralAttention, AdditiveAttention
    
    EMBED_DIM = 256
    HIDDEN_DIM = 512
    NUM_LAYERS = 1
    DROPOUT = 0.0
    
    encoder = Encoder(
        vocab_size=src_vocab_size,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    )
    
    if attention_type == 'general':
        attention = GeneralAttention(hidden_dim=HIDDEN_DIM)
    else:
        attention = AdditiveAttention(hidden_dim=HIDDEN_DIM)
    
    decoder = Decoder(
        vocab_size=tgt_vocab_size,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        attention=attention,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    )
    
    model = Seq2Seq(encoder, decoder, device)
    
    # Load weights and move to device
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)  # เพิ่มบรรทัดนี้
    model.eval()
    
    return model


# =============================================================================
# TRANSLATION FUNCTION
# =============================================================================

def translate_sentence(model, sentence, src_vocab, tgt_vocab, device):
    """Translate a Thai sentence to English."""
    # Ensure model is on device
    model = model.to(device)
    
    src_tokens = tokenize_th(sentence)
    src_indices = src_vocab.encode(src_tokens)
    
    # Create tensor and move to device
    src_tensor = torch.tensor([src_indices], dtype=torch.long).to(device)
    
    pred_indices, attentions = model.translate(src_tensor)
    pred_tokens = tgt_vocab.decode(pred_indices, remove_special=True)
    translation = ' '.join(pred_tokens)
    
    return translation, src_tokens, pred_tokens, attentions


# =============================================================================
# ATTENTION VISUALIZATION
# =============================================================================

def create_attention_plot_base64(src_tokens, pred_tokens, attentions):
    """Create attention heatmap and return as base64 string."""
    
    if len(pred_tokens) == 0 or len(attentions) == 0:
        return None
    
    attn_matrix = np.array(attentions).squeeze()
    
    if len(attn_matrix.shape) == 1:
        attn_matrix = attn_matrix.reshape(1, -1)
    
    attn_matrix = attn_matrix[:len(pred_tokens), :len(src_tokens)]
    
    fig, ax = plt.subplots(figsize=(max(8, len(src_tokens) * 0.8), max(6, len(pred_tokens) * 0.5)))
    
    cax = ax.matshow(attn_matrix, cmap='Blues')
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    
    ax.set_xticks(range(len(src_tokens)))
    ax.set_yticks(range(len(pred_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha='left', fontsize=10)
    ax.set_yticklabels(pred_tokens, fontsize=10)
    
    ax.set_xlabel('Source (Thai)', fontsize=12)
    ax.set_ylabel('Target (English)', fontsize=12)
    ax.set_title('Attention Weights', fontsize=14, pad=20)
    
    plt.tight_layout()
    
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    plt.close(fig)
    
    return image_base64