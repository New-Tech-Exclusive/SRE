
import torch
import torch.nn as nn
from typing import List, Optional
import math

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    print("Warning: tiktoken not available, using fallback tokenizer")

class SRETokenizer:
    """Real BPE Tokenizer using tiktoken (GPT-2 encoding)"""
    def __init__(self):
        if TIKTOKEN_AVAILABLE:
            self.tokenizer = tiktoken.get_encoding("gpt2")
            self.vocab_size = self.tokenizer.n_vocab
        else:
            # Fallback to simple char-level tokenizer
            self.vocab_size = 256
            self.tokenizer = None
            
    def encode(self, text: str) -> List[int]:
        if self.tokenizer:
            return self.tokenizer.encode(text)
        else:
            # Char-level fallback
            return [ord(c) % 256 for c in text[:512]]
    
    def decode(self, token_ids: List[int]) -> str:
        if self.tokenizer:
            return self.tokenizer.decode(token_ids)
        else:
            # Char-level fallback
            return ''.join([chr(min(t, 255)) for t in token_ids])
    
    def batch_encode(self, texts: List[str], max_length: int = 512) -> torch.Tensor:
        """Encode batch of texts with padding"""
        encoded = [self.encode(text)[:max_length] for text in texts]
        max_len = max(len(e) for e in encoded) if encoded else 1
        
        batch = torch.zeros(len(texts), max_len, dtype=torch.long)
        for i, enc in enumerate(encoded):
            batch[i, :len(enc)] = torch.tensor(enc)
        return batch


class LocalAttention(nn.Module):
    """Sliding window local attention mechanism"""
    def __init__(self, d_model: int, n_heads: int, window_size: int = 128):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.window_size = window_size
        self.head_dim = d_model // n_heads
        
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        
        # Compute Q, K, V
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply local attention mask (sliding window)
        if seq_len > self.window_size:
            local_mask = torch.ones(seq_len, seq_len, device=x.device)
            for i in range(seq_len):
                start = max(0, i - self.window_size // 2)
                end = min(seq_len, i + self.window_size // 2)
                local_mask[i, :start] = 0
                local_mask[i, end:] = 0
            scores = scores.masked_fill(local_mask.unsqueeze(0).unsqueeze(0) == 0, float('-inf'))
        
        # Apply padding mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))
        
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, d_model)
        out = self.out_proj(out)
        
        return out


class Encoder(nn.Module):
    def __init__(self, vocab_size: int = 50257, d_model: int = 768, num_layers: int = 6, 
                 n_heads: int = 12, window_size: int = 128, max_seq_len: int = 1024):
        """
        Enhanced Encoder with real BPE tokenization and local attention.
        """
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        
        # Use local attention layers
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'attn': LocalAttention(d_model, n_heads, window_size),
                'norm1': nn.LayerNorm(d_model),
                'ffn': nn.Sequential(
                    nn.Linear(d_model, 4 * d_model),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(4 * d_model, d_model),
                    nn.Dropout(0.1)
                ),
                'norm2': nn.LayerNorm(d_model)
            })
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(0.1)
        self._init_weights()
        
    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.normal_(self.pos_encoding, std=0.02)
        
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len) - 1 for real tokens, 0 for padding
        Returns:
            encoded_state: (batch_size, seq_len, d_model)
        """
        batch_size, seq_len = input_ids.shape
        
        # Embed tokens and add positional encoding
        x = self.embedding(input_ids)
        x = x + self.pos_encoding[:, :seq_len, :]
        x = self.dropout(x)
        
        # Apply transformer layers with local attention
        for layer in self.layers:
            # Self-attention with residual
            attn_out = layer['attn'](layer['norm1'](x), attention_mask)
            x = x + attn_out
            
            # FFN with residual
            ffn_out = layer['ffn'](layer['norm2'](x))
            x = x + ffn_out
        
        return x
