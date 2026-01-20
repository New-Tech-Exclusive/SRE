
import torch
import torch.nn as nn
from typing import Optional
import math

class TransformerDecoderLayer(nn.Module):
    """Single transformer decoder layer"""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        # Self-attention with causal mask
        attn_out, _ = self.self_attn(x, x, x, attn_mask=mask, need_weights=False)
        x = self.norm1(x + self.dropout(attn_out))
        
        # FFN
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        return x

class LangNode(nn.Module):
    def __init__(self, vocab_size: int = 50257, d_model: int = 768, num_layers: int = 6, 
                 n_heads: int = 12, max_seq_len: int = 1024, dropout: float = 0.1):
        """
        GPT-style Transformer Decoder for token generation.
        Replaces LSTM with proper autoregressive transformer.
        """
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        
        # Token and position embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        
        # Constraint conditioning layer
        self.constraint_proj = nn.Linear(d_model, d_model)
        
        # Transformer decoder layers
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, n_heads, dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Output head
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Tie weights between embedding and output
        self.lm_head.weight = self.token_embedding.weight
        
        self._init_weights()
        
    def _init_weights(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.pos_embedding, std=0.02)
        
    def _create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create causal attention mask"""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask
    
    def forward(self, input_ids: torch.Tensor, constraint_vector: Optional[torch.Tensor] = None):
        """
        Args:
            input_ids: (batch_size, seq_len)
            constraint_vector: (batch_size, d_model) - optional constraint conditioning
        Returns:
            logits: (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Embed tokens
        x = self.token_embedding(input_ids)
        x = x + self.pos_embedding[:, :seq_len, :]
        
        # Add constraint conditioning if provided
        if constraint_vector is not None:
            constraint_emb = self.constraint_proj(constraint_vector).unsqueeze(1)
            x = x + constraint_emb
        
        x = self.dropout(x)
        
        # Create causal mask
        causal_mask = self._create_causal_mask(seq_len, device)
        
        # Apply transformer layers
        for layer in self.layers:
            x = layer(x, causal_mask)
        
        x = self.norm(x)
        logits = self.lm_head(x)
        
        return logits
    
    def generate(self, prompt_ids: torch.Tensor, max_length: int = 100, 
                 temperature: float = 1.0, top_k: int = 50, 
                 constraint_vector: Optional[torch.Tensor] = None):
        """
        Autoregressive generation.
        
        Args:
            prompt_ids: (batch_size, prompt_len)
            max_length: maximum tokens to generate
            temperature: sampling temperature
            top_k: top-k sampling
            constraint_vector: optional constraint conditioning
        Returns:
            generated_ids: (batch_size, total_len)
        """
        self.eval()
        batch_size = prompt_ids.shape[0]
        device = prompt_ids.device
        
        generated = prompt_ids
        
        with torch.no_grad():
            for _ in range(max_length):
                # Forward pass
                logits = self.forward(generated, constraint_vector)
                next_token_logits = logits[:, -1, :] / temperature
                
                # Top-k sampling
                if top_k > 0:
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # Sample
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Append to sequence
                generated = torch.cat([generated, next_token], dim=1)
                
                # Stop if max length reached
                if generated.shape[1] >= prompt_ids.shape[1] + max_length:
                    break
        
        return generated
