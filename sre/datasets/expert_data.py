"""
Expert Critic Dataset: Correct vs Incorrect Answer Pairs
"""
import torch
from torch.utils.data import Dataset
import random
import os
import json

from datasets import load_dataset

class ExpertDataset(Dataset):
    def __init__(self, split='train', size=1000, data_path="data/processed/expert_data.json", prefer_stream=True):
        self.split = split
        self.data = []
        
        if prefer_stream:
            print(f"Propagating streaming-first policy (gsm8k)...")
            self.data = self._shallow_fetch(size)
            
            # If stream failed or returned less than requested, try to fill from local
            if len(self.data) < size and os.path.exists(data_path):
                print(f"Filling remaining {size - len(self.data)} samples from local processed data...")
                with open(data_path, 'r') as f:
                    local_data = json.load(f)
                    self.data.extend(local_data[:(size - len(self.data))])
        else:
            # Traditional local-first logic
            if os.path.exists(data_path):
                with open(data_path, 'r') as f:
                    self.data = json.load(f)
                if len(self.data) > size:
                    self.data = self.data[:size]
            else:
                print(f"\n[!] DATA MISSING: {data_path} not found. Streaming instead...")
                self.data = self._shallow_fetch(size)

    def _shallow_fetch(self, size):
        """Fetch real math Q&A and mutate to create incorrect answers"""
        dataset_hf = load_dataset("gsm8k", "main", split="train", streaming=True)
        data = []
        count = 0
        
        for item in dataset_hf:
            if count >= size:
                break
            
            q = item['question']
            correct = item['answer']
            
            # Simple heuristic mutation for incorrect answer
            # Find a number in the correct answer and change it
            incorrect = correct
            import re
            numbers = re.findall(r'\d+', correct)
            if numbers:
                old_num = random.choice(numbers)
                new_num = str(int(old_num) + random.randint(1, 10))
                incorrect = correct.replace(old_num, new_num, 1)
            else:
                incorrect = correct + " (Wait, this is actually incorrect because of a logic error)."
            
            data.append({
                'question': q,
                'correct': correct,
                'incorrect': incorrect
            })
            count += 1
            if count % 100 == 0:
                print(f"Fetched {count}/{size} math pairs from HF...")
                
        return data
        
    def _generate_data(self, size):
        """Generate pairs of (question, correct_answer, incorrect_answer)"""
        
        qa_pairs = [
            # Coding
            ("Write a function to reverse a string in Python",
             "def reverse_string(s):\n    return s[::-1]",
             "def reverse_string(s):\n    return s"),
            
            ("How do you check if a number is even?",
             "def is_even(n):\n    return n % 2 == 0",
             "def is_even(n):\n    return n / 2"),
            
            ("Create a function to find the maximum in a list",
             "def find_max(lst):\n    return max(lst) if lst else None",
             "def find_max(lst):\n    return lst[0]"),
            
            # Math
            ("What is 15 + 27?",
             "15 + 27 = 42",
             "15 + 27 = 52"),
            
            ("Solve for x: 2x + 5 = 15",
             "2x = 10, so x = 5",
             "2x = 15, so x = 7.5"),
            
            ("What is the derivative of x^2?",
             "The derivative of x^2 is 2x",
             "The derivative of x^2 is x"),
            
            # Factual
            ("Who wrote Romeo and Juliet?",
             "William Shakespeare wrote Romeo and Juliet",
             "Charles Dickens wrote Romeo and Juliet"),
            
            ("What is the capital of France?",
             "The capital of France is Paris",
             "The capital of France is London"),
            
            ("When did World War II end?",
             "World War II ended in 1945",
             "World War II ended in 1918"),
            
            # Reasoning
            ("If all cats are mammals and all mammals are animals, what can we conclude?",
             "We can conclude that all cats are animals (transitive property)",
             "We can conclude that all animals are cats"),
            
            ("What happens when you heat water to 100°C at sea level?",
             "Water boils and turns into steam at 100°C at sea level",
             "Water freezes at 100°C at sea level"),
            
            ("Why do objects fall to the ground?",
             "Objects fall due to gravity, which pulls them toward Earth's center",
             "Objects fall because they are heavy"),
            
            # Creative (structure/coherence)
            ("Write a haiku about spring",
             "Cherry blossoms bloom\nGentle breeze carries petals\nSpring awakens life",
             "Spring is nice and warm\nFlowers grow everywhere now\nI like the spring time very much indeed"),
            
            ("Describe a sunset",
             "The sun dipped below the horizon, painting the sky in brilliant shades of orange and crimson",
             "The sun went down and it got dark outside"),
            
            # Code quality
            ("Write clean code to sum a list",
             "def sum_list(numbers):\n    \"\"\"Return the sum of numbers in the list.\"\"\"\n    return sum(numbers)",
             "def s(l):\n x=0\n for i in l:x=x+i\n return x"),
        ]
        
        # Expand dataset by adding variations
        data = []
        for _ in range(size):
            q, correct, incorrect = random.choice(qa_pairs)
            
            # Add some noise/variations
            if random.random() < 0.3:
                q = q + " Please explain."
            
            data.append({
                'question': q,
                'correct': correct,
                'incorrect': incorrect
            })
            
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        return item['question'], item['correct'], item['incorrect']
