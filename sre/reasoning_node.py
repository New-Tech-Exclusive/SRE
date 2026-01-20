
import torch
import torch.nn as nn

class ReasoningNode(nn.Module):
    def __init__(self, d_model: int = 768, dropout: float = 0.1):
        """
        Enhanced Reasoning Node: Determines if output is complete/terminal.
        Uses multi-step reasoning capability.
        """
        super().__init__()
        
        # Multi-layer reasoning network
        self.reasoning_layers = nn.Sequential(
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
        )
        
        # Separate heads for different aspects of completion
        self.completeness_head = nn.Linear(d_model // 4, 1)
        self.coherence_head = nn.Linear(d_model // 4, 1)
        self.correctness_head = nn.Linear(d_model // 4, 1)
        
        # Final aggregation
        self.final_scorer = nn.Sequential(
            nn.Linear(3, 8),
            nn.GELU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, sequence_embedding: torch.Tensor) -> torch.Tensor:
        """
        Args:
            sequence_embedding: (batch_size, d_model)
        Returns:
            score: (batch_size, 1) - probability of being complete/terminal
        """
        # Extract reasoning features
        features = self.reasoning_layers(sequence_embedding)
        
        # Evaluate different aspects (raw logits)
        completeness_logits = self.completeness_head(features)
        coherence_logits = self.coherence_head(features)
        correctness_logits = self.correctness_head(features)
        
        # Combine raw scores for final decision
        combined = torch.cat([completeness_logits, coherence_logits, correctness_logits], dim=1)
        final_score = self.final_scorer(combined)
        
        return final_score
    
    def get_detailed_scores(self, sequence_embedding: torch.Tensor):
        """Get individual aspect scores for debugging/analysis"""
        features = self.reasoning_layers(sequence_embedding)
        
        return {
            'completeness': torch.sigmoid(self.completeness_head(features)),
            'coherence': torch.sigmoid(self.coherence_head(features)),
            'correctness': torch.sigmoid(self.correctness_head(features))
        }
