import torch
import torch.nn as nn
import numpy as np


class Encoder(nn.Module):
    """
    Bidirectional GRU Encoder.
    
    Reads the source sentence (Thai) and produces hidden states
    for all positions, which will be used by the attention mechanism.
    """
    
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=1, dropout=0.5):
        super(Encoder, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0
        )
        
        # Bidirectional GRU
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Combine bidirectional hidden states
        self.fc = nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        encoder_outputs, hidden = self.gru(embedded)
        
        # Combine forward and backward hidden states
        hidden_combined = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        hidden = torch.tanh(self.fc(hidden_combined)).unsqueeze(0)
        
        return encoder_outputs, hidden


class GeneralAttention(nn.Module):
    """
    General Attention (Luong et al., 2015)
    
    Formula: e_i = s^T * W * h_i
    """
    
    def __init__(self, hidden_dim):
        super(GeneralAttention, self).__init__()
        self.W = nn.Linear(hidden_dim * 2, hidden_dim * 2, bias=False)
    
    def forward(self, decoder_hidden, encoder_outputs, mask=None):
        transformed = self.W(encoder_outputs)
        scores = torch.bmm(transformed, decoder_hidden.unsqueeze(2)).squeeze(2)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e10)
        
        attention_weights = torch.softmax(scores, dim=1)
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs).squeeze(1)
        
        return attention_weights, context


class AdditiveAttention(nn.Module):
    """
    Additive Attention (Bahdanau et al., 2015)
    
    Formula: e_i = v^T * tanh(W1 * h_i + W2 * s)
    """
    
    def __init__(self, hidden_dim):
        super(AdditiveAttention, self).__init__()
        self.W1 = nn.Linear(hidden_dim * 2, hidden_dim * 2, bias=False)
        self.W2 = nn.Linear(hidden_dim * 2, hidden_dim * 2, bias=False)
        self.v = nn.Linear(hidden_dim * 2, 1, bias=False)
    
    def forward(self, decoder_hidden, encoder_outputs, mask=None):
        batch_size, src_len, _ = encoder_outputs.shape
        
        encoder_transformed = self.W1(encoder_outputs)
        decoder_transformed = self.W2(decoder_hidden).unsqueeze(1).expand(-1, src_len, -1)
        
        combined = torch.tanh(encoder_transformed + decoder_transformed)
        scores = self.v(combined).squeeze(2)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e10)
        
        attention_weights = torch.softmax(scores, dim=1)
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs).squeeze(1)
        
        return attention_weights, context


class Decoder(nn.Module):
    """
    GRU Decoder with Attention.
    
    Generates target sentence (English) one token at a time,
    using attention to focus on relevant parts of the source.
    """
    
    def __init__(self, vocab_size, embed_dim, hidden_dim, attention, num_layers=1, dropout=0.5):
        super(Decoder, self).__init__()
        
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.attention = attention
        
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0
        )
        
        self.gru = nn.GRU(
            input_size=embed_dim + hidden_dim * 2,
            hidden_size=hidden_dim * 2,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc_out = nn.Linear(hidden_dim * 2 + hidden_dim * 2 + embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input_token, hidden, encoder_outputs, mask=None):
        embedded = self.dropout(self.embedding(input_token.unsqueeze(1)))
        
        attention_weights, context = self.attention(
            hidden.squeeze(0), 
            encoder_outputs, 
            mask
        )
        
        gru_input = torch.cat((embedded, context.unsqueeze(1)), dim=2)
        output, hidden = self.gru(gru_input, hidden)
        
        prediction_input = torch.cat((
            output.squeeze(1),
            context,
            embedded.squeeze(1)
        ), dim=1)
        
        prediction = self.fc_out(prediction_input)
        
        return prediction, hidden, attention_weights


class Seq2Seq(nn.Module):
    """
    Complete Sequence-to-Sequence model with Attention.
    
    Combines Encoder, Attention, and Decoder for translation.
    """
    
    def __init__(self, encoder, decoder, device):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
    
    def create_mask(self, src):
        mask = (src != 0).float()
        return mask
    
    def translate(self, src, max_len=50, sos_idx=1, eos_idx=2):
        """
        Translate a source sentence (inference mode).
        """
        self.eval()
        
        # Move model to device
        self.to(self.device)
        
        with torch.no_grad():
            # Ensure everything is on the same device
            src = src.to(self.device)
            
            # Create mask on same device
            mask = (src != 0).float().to(self.device)
            
            # Encode
            encoder_outputs, hidden = self.encoder(src)
            
            # Initial input token
            input_token = torch.LongTensor([sos_idx]).to(self.device)
            
            tokens = []
            attentions = []
            
            for _ in range(max_len):
                output, hidden, attention = self.decoder(
                    input_token, hidden, encoder_outputs, mask
                )
                
                pred_token = output.argmax(1).item()
                tokens.append(pred_token)
                attentions.append(attention.cpu().numpy())
                
                if pred_token == eos_idx:
                    break
                
                input_token = torch.LongTensor([pred_token]).to(self.device)
        
        return tokens, attentions