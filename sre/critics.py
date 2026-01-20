
import torch
import torch.nn as nn
from abc import ABC, abstractmethod

class BaseCritic(nn.Module, ABC):
    @abstractmethod
    def evaluate(self, state):
        pass

class ExpertCritic(BaseCritic):
    def __init__(self, d_model: int = 768, critic_type: str = "correctness", dropout: float = 0.1):
        """
        Enhanced Expert Critic for discriminating quality.
        Uses deeper network for better feature extraction.
        """
        super().__init__()
        self.critic_type = critic_type
        
        # Deep discriminator network
        self.discriminator = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(d_model // 2, d_model // 4),
            nn.LayerNorm(d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(d_model // 4, 1)
        )
        
        # Projection head for contrastive learning
        self.projection = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 128)  # Embedding dimension for contrastive loss
        )
        
    def evaluate(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: (batch_size, d_model)
        Returns:
            score: (batch_size, 1) - raw score (not sigmoid, for flexibility)
        """
        return self.discriminator(state)
    
    def get_embedding(self, state: torch.Tensor) -> torch.Tensor:
        """Get embedding for contrastive learning"""
        return self.projection(state)

class ReasoningCritic(BaseCritic):
    def __init__(self, d_model: int = 768, dropout: float = 0.1):
        """
        Enhanced Reasoning Critic for global evaluation.
        """
        super().__init__()
        
        # Multi-layer discriminator
        self.global_evaluator = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(d_model // 4, 1)
        )
        
    def evaluate(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: (batch_size, d_model)
        Returns:
            score: (batch_size, 1)
        """
        return self.global_evaluator(state)
