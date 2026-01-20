"""
Reasoning Dataset: Complete vs Incomplete reasoning chains
For training the Reasoning Node to determine if output is terminal
"""
import torch
from torch.utils.data import Dataset
import random
import os
import json

from datasets import load_dataset

class ReasoningDataset(Dataset):
    def __init__(self, split='train', size=1000, data_path="data/processed/reasoning_data.json", prefer_stream=True):
        self.split = split
        self.data = []
        
        if prefer_stream:
            print(f"Propagating streaming-first policy (gsm8k)...")
            self.data = self._shallow_fetch(size)
            
            if len(self.data) < size and os.path.exists(data_path):
                print(f"Filling remaining {size - len(self.data)} samples from local processed data...")
                with open(data_path, 'r') as f:
                    local_data = json.load(f)
                    self.data.extend(local_data[:(size - len(self.data))])
        else:
            if os.path.exists(data_path):
                with open(data_path, 'r') as f:
                    self.data = json.load(f)
                if len(self.data) > size:
                    self.data = self.data[:size]
            else:
                print(f"\n[!] DATA MISSING: {data_path} not found. Streaming instead...")
                self.data = self._shallow_fetch(size)

    def _shallow_fetch(self, size):
        """Fetch real reasoning chains and truncate them for incomplete examples"""
        dataset_hf = load_dataset("gsm8k", "main", split="train", streaming=True)
        data = []
        count = 0
        
        for item in dataset_hf:
            if count >= (size // 2): # We generate 2 examples per item
                break
            
            prompt = item['question']
            rational = item['answer']
            
            # 1. Complete example
            data.append({
                'prompt': prompt,
                'draft': rational,
                'is_complete': 1.0
            })
            
            # 2. Incomplete example (truncate at random sentence)
            import re
            sentences = re.split(r'(?<=[.!?])\s+', rational)
            if len(sentences) > 1:
                truncated = " ".join(sentences[:-random.randint(1, min(3, len(sentences)-1))])
                if not truncated: truncated = sentences[0][:len(sentences[0])//2]
            else:
                truncated = rational[:len(rational)//2]
                
            data.append({
                'prompt': prompt,
                'draft': truncated,
                'is_complete': 0.0
            })
            
            count += 1
            if count % 50 == 0:
                print(f"Fetched {count*2}/{size} reasoning chains from HF...")
                
        return data
        
    def _generate_data(self, size):
        """Generate examples of complete and incomplete reasoning"""
        
        examples = [
            # Complete reasoning chains
            {
                'prompt': 'Solve: 2x + 5 = 15',
                'draft': 'Step 1: Subtract 5 from both sides\n2x = 10\n\nStep 2: Divide by 2\nx = 5\n\nAnswer: x = 5',
                'is_complete': 1.0,
                'reason': 'Full solution with steps and final answer'
            },
            {
                'prompt': 'Write a function to reverse a string',
                'draft': 'def reverse_string(s):\n    return s[::-1]\n\nThis function takes a string and returns it reversed using Python slicing.',
                'is_complete': 1.0,
                'reason': 'Complete code with explanation'
            },
            {
                'prompt': 'Explain photosynthesis',
                'draft': 'Photosynthesis is the process by which plants convert light energy into chemical energy. Chlorophyll in plant cells absorbs sunlight, which is used to convert CO2 and H2O into glucose (C6H12O6) and oxygen (O2). This process occurs primarily in the chloroplasts of plant cells.',
                'is_complete': 1.0,
                'reason': 'Complete explanation with details'
            },
            {
                'prompt': 'What is the capital of France?',
                'draft': 'The capital of France is Paris.',
                'is_complete': 1.0,
                'reason': 'Direct complete answer'
            },
            
            # Incomplete reasoning chains
            {
                'prompt': 'Solve: 2x + 5 = 15',
                'draft': 'Step 1: Subtract 5 from both sides\n2x = 10\n\nStep 2: Divide by',
                'is_complete': 0.0,
                'reason': 'Incomplete - cut off mid-sentence'
            },
            {
                'prompt': 'Solve: 2x + 5 = 15',
                'draft': '2x = 10',
                'is_complete': 0.0,
                'reason': 'Incomplete - missing final answer'
            },
            {
                'prompt': 'Write a function to reverse a string',
                'draft': 'def reverse_string(s):\n    return s[:',
                'is_complete': 0.0,
                'reason': 'Incomplete code'
            },
            {
                'prompt': 'Write a function to reverse a string',
                'draft': 'Here is how you would reverse a string in Python:',
                'is_complete': 0.0,
                'reason': 'No actual code provided'
            },
            {
                'prompt': 'Explain photosynthesis',
                'draft': 'Photosynthesis is the process by which plants',
                'is_complete': 0.0,
                'reason': 'Incomplete explanation'
            },
            {
                'prompt': 'Explain photosynthesis',
                'draft': 'Photosynthesis involves light and plants.',
                'is_complete': 0.0,
                'reason': 'Too vague, lacks detail'
            },
            {
                'prompt': 'What is the capital of France?',
                'draft': 'The capital of France is',
                'is_complete': 0.0,
                'reason': 'Incomplete answer'
            },
            {
                'prompt': 'What is the capital of France?',
                'draft': 'France is a country in Europe and',
                'is_complete': 0.0,
                'reason': 'Doesn\'t answer the question'
            },
            
            # Edge cases
            {
                'prompt': 'Calculate 5 + 3',
                'draft': '5 + 3 = 8',
                'is_complete': 1.0,
                'reason': 'Simple complete answer'
            },
            {
                'prompt': 'Calculate 5 + 3',
                'draft': '5 + 3 =',
                'is_complete': 0.0,
                'reason': 'Missing result'
            },
            {
                'prompt': 'List three primary colors',
                'draft': 'The three primary colors are red, blue, and yellow.',
                'is_complete': 1.0,
                'reason': 'Complete list'
            },
            {
                'prompt': 'List three primary colors',
                'draft': 'The primary colors are red and blue',
                'is_complete': 0.0,
                'reason': 'Incomplete list'
            },
        ]
        
        data = []
        for _ in range(size):
            example = random.choice(examples)
            data.append(example.copy())
            
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        return item['prompt'], item['draft'], item['is_complete']
