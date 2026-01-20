
import torch
import sys
import os
sys.path.append(os.getcwd())

from sre.datasets.reasoning_data import ReasoningDataset
from sre.encoder import SRETokenizer

def debug_data():
    dataset = ReasoningDataset(split='train', size=10)
    print(f"Dataset size: {len(dataset)}")
    
    tokenizer = SRETokenizer()
    
    for i in range(min(4, len(dataset))):
        prompt, draft, label = dataset[i]
        print(f"\n--- Example {i} (Label: {label}) ---")
        print(f"PROMPT: {prompt}")
        print(f"DRAFT: {draft}")
        
        # Check tokenization
        combined = prompt + " " + draft
        tokens = tokenizer.encode(combined, max_length=512)
        print(f"Token count: {tokens.shape[1]}")
        print(f"Tokens: {tokens[0, :10]}...")

if __name__ == "__main__":
    debug_data()
