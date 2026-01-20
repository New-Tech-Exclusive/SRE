"""
Generation Dataset: Text generation with constraints
Includes negative constraint training (e.g., avoid certain patterns)
"""
import torch
from torch.utils.data import Dataset
import random
import os
import json

from datasets import load_dataset

class GenerationDataset(Dataset):
    def __init__(self, split='train', size=1000, data_path="data/processed/generation_data.json", prefer_stream=True):
        self.split = split
        self.data = []
        
        if prefer_stream:
            print(f"Propagating streaming-first policy (alpaca)...")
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
        """Fetch real instructions and synthesize shallow constraints"""
        dataset_hf = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
        data = []
        count = 0
        
        for item in dataset_hf:
            if count >= size:
                break
            
            instruction = item['instruction']
            input_text = item['input']
            output_text = item['output']
            
            prompt = instruction
            if input_text:
                prompt += f"\nInput: {input_text}"
            
            # Simple heuristic constraints
            constraints = {
                'forbidden_words': ["literally", "basically"] if random.random() > 0.5 else [],
                'style': "professional" if len(output_text) > 100 else "concise",
                'required_elements': []
            }
            
            data.append({
                'prompt': prompt,
                'completion': output_text,
                'constraints': constraints
            })
            count += 1
            if count % 100 == 0:
                print(f"Fetched {count}/{size} instructions from HF...")
                
        return data
        
    def _generate_data(self, size):
        """Generate prompt-completion pairs with constraints"""
        
        examples = [
            # Code generation
            {
                'prompt': 'Write a Python function to calculate factorial',
                'completion': 'def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)',
                'constraints': {'has_docstring': False, 'has_type_hints': False}
            },
            {
                'prompt': 'Create a function to check if a string is a palindrome',
                'completion': 'def is_palindrome(s):\n    s = s.lower().replace(" ", "")\n    return s == s[::-1]',
                'constraints': {'has_docstring': False, 'has_type_hints': False}
            },
            {
                'prompt': 'Implement binary search',
                'completion': 'def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1',
                'constraints': {'has_docstring': False, 'has_type_hints': False}
            },
            
            # Explanations
            {
                'prompt': 'Explain how photosynthesis works',
                'completion': 'Photosynthesis is the process by which plants convert light energy into chemical energy. Plants use chlorophyll to absorb sunlight, then combine carbon dioxide from the air with water from the soil to produce glucose and oxygen.',
                'constraints': {'avoid_ai_phrases': True, 'professional_tone': True}
            },
            {
                'prompt': 'What is machine learning?',
                'completion': 'Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It uses algorithms to identify patterns in data and make predictions or decisions.',
                'constraints': {'avoid_ai_phrases': True, 'professional_tone': True}
            },
            
            # Creative writing
            {
                'prompt': 'Write a short story opening about a detective',
                'completion': 'The rain hammered against the office window as Detective Sarah Chen studied the photograph. Three victims, three crime scenes, and not a single witness. She lit a cigarette and leaned back in her chair, knowing this case would haunt her until she found the truth.',
                'constraints': {'creative': True, 'vivid_imagery': True}
            },
            {
                'prompt': 'Describe a futuristic city',
                'completion': 'Towers of glass and steel pierced the smog-filled sky, their surfaces alive with holographic advertisements. Flying vehicles weaved between buildings while pedestrians hurried along suspended walkways, their faces illuminated by the glow of augmented reality displays.',
                'constraints': {'creative': True, 'vivid_imagery': True}
            },
            
            # Math solutions
            {
                'prompt': 'Solve: 3x + 7 = 22',
                'completion': 'Step 1: Subtract 7 from both sides\n3x = 15\n\nStep 2: Divide both sides by 3\nx = 5\n\nTherefore, x = 5',
                'constraints': {'show_steps': True, 'clear_format': True}
            },
            {
                'prompt': 'Find the area of a circle with radius 5',
                'completion': 'Formula: A = πr²\n\nGiven: r = 5\n\nA = π(5)²\nA = 25π\nA ≈ 78.54 square units',
                'constraints': {'show_steps': True, 'clear_format': True}
            },
            
            # Constrained generation (avoid certain words/patterns)
            {
                'prompt': 'Explain gravity without using the word "force"',
                'completion': 'Gravity is the natural phenomenon by which objects with mass attract one another. The Earth pulls objects toward its center, which is why things fall downward. This attraction becomes stronger with greater mass and weaker with distance.',
                'constraints': {'forbidden_words': ['force'], 'avoid_ai_phrases': True}
            },
            {
                'prompt': 'Describe a computer without using "technology" or "digital"',
                'completion': 'A computer is an electronic device that processes information according to programmed instructions. It consists of hardware components like a processor, memory, and storage that work together to perform calculations and run applications.',
                'constraints': {'forbidden_words': ['technology', 'digital'], 'avoid_ai_phrases': True}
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
        return item['prompt'], item['completion'], item['constraints']
