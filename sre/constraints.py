
from dataclasses import dataclass, field
from typing import List, Dict, Any

@dataclass
class ConstraintPack:
    """
    Aggregates signals from critics to guide the generator.
    """
    required_elements: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    confidence_threshold: float = 0.8
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_constraint(self, key: str, value: Any):
        self.metadata[key] = value

    def to_embedding(self):
        # Placeholder: in a real system, this would convert textual/discrete constraints 
        # into a dense vector to be concatenated with the prompt.
        pass
