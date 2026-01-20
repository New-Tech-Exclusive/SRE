
import torch
import torch.nn as nn

class Router(nn.Module):
    def __init__(self, d_model: int = 768, num_intents: int = 5, num_tasks: int = 3, dropout: float = 0.1):
        """
        Enhanced Router for Intent and Task Detection.
        Uses deeper architecture for better feature extraction.
        """
        super().__init__()
        
        # Feature extraction layers
        self.feature_extractor = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Separate heads for intent and task
        self.intent_head = nn.Sequential(
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, num_intents)
        )
        
        self.task_head = nn.Sequential(
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, num_tasks)
        )
        
        # Attention pooling for better sequence aggregation
        self.attention_pool = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Softmax(dim=1)
        )
        
    def forward(self, encoded_state: torch.Tensor):
        """
        Args:
            encoded_state: (batch_size, seq_len, d_model)
        Returns:
            intent_logits: (batch_size, num_intents)
            task_logits: (batch_size, num_tasks)
        """
        # Attention-based pooling instead of simple mean
        attn_weights = self.attention_pool(encoded_state)  # (batch, seq_len, 1)
        pooled = (encoded_state * attn_weights).sum(dim=1)  # (batch, d_model)
        
        # Extract features
        features = self.feature_extractor(pooled)
        
        # Classify intent and task
        intent_logits = self.intent_head(features)
        task_logits = self.task_head(features)
        
        return intent_logits, task_logits
