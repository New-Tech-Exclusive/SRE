"""
Router Dataset: Task Classification
Categories: coding, math, creative_writing, factual_qa, reasoning
"""
import torch
from torch.utils.data import Dataset
import json
import random
import os

from datasets import load_dataset

class RouterDataset(Dataset):
    def __init__(self, split='train', size=1000, data_path="data/processed/router_data.json", prefer_stream=True):
        self.split = split
        self.data = []
        
        if prefer_stream:
            print(f"Propagating streaming-first policy (ag_news)...")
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
        """Fetch real text directly from HF if LLM-processed data is missing"""
        dataset_hf = load_dataset("ag_news", split="train", streaming=True)
        data = []
        count = 0
        
        # In shallow mode, we map HF labels to SRE labels if possible
        # ag_news labels: 0: World, 1: Sports, 2: Business, 3: Sci/Tech
        # SRE intents: 0: coding, 1: math, 2: creative_writing, 3: factual_qa, 4: reasoning
        
        for item in dataset_hf:
            if count >= size:
                break
            
            label = item['label']
            text = item['text']
            
            # Heuristic mapping for shallow mode
            if label == 3: # Sci/Tech
                intent = 3 if "discover" in text.lower() else 0 # Guess factual vs coding
            elif label == 2: # Business
                intent = 3 # Factual
            elif label == 1: # Sports
                intent = 3 # Factual
            else: # World
                intent = 3 # Factual
            
            data.append({
                'text': text,
                'intent': intent,
                'task': random.randint(0, 2)
            })
            count += 1
            if count % 100 == 0:
                print(f"Fetched {count}/{size} examples from HF...")
        
        return data

    def _generate_data(self, size):
        """Generate synthetic task classification data"""
        templates = {
            0: {  # Coding
                'name': 'coding',
                'templates': [
                    "Write a Python function to {}",
                    "Implement {} in JavaScript",
                    "Debug this code: {}",
                    "Create a class for {}",
                    "Write a script that {}",
                    "How do I {} in Python?",
                    "Fix this bug: {}",
                    "Optimize this code: {}",
                ]
            },
            1: {  # Math
                'name': 'math',
                'templates': [
                    "Solve: {}",
                    "What is {}?",
                    "Calculate {}",
                    "Find the derivative of {}",
                    "Integrate {}",
                    "Prove that {}",
                    "If x = {}, find y",
                    "Simplify: {}",
                ]
            },
            2: {  # Creative Writing
                'name': 'creative_writing',
                'templates': [
                    "Write a story about {}",
                    "Create a poem about {}",
                    "Describe {} in vivid detail",
                    "Write a dialogue between {}",
                    "Compose a song about {}",
                    "Draft an essay on {}",
                    "Imagine a world where {}",
                    "Tell me a tale of {}",
                ]
            },
            3: {  # Factual QA
                'name': 'factual_qa',
                'templates': [
                    "What is {}?",
                    "Who was {}?",
                    "When did {} happen?",
                    "Where is {}?",
                    "Why does {}?",
                    "How does {} work?",
                    "Explain {}",
                    "Define {}",
                ]
            },
            4: {  # Reasoning
                'name': 'reasoning',
                'templates': [
                    "If {}, then what?",
                    "Why would {}?",
                    "What are the implications of {}?",
                    "Compare {} and {}",
                    "Analyze {}",
                    "What would happen if {}?",
                    "Evaluate the argument: {}",
                    "Consider the scenario: {}",
                ]
            }
        }
        
        fillers = {
            0: ["sort a list", "reverse a string", "find duplicates", "merge two arrays", 
                "implement binary search", "create a REST API", "parse JSON data"],
            1: ["2x + 5 = 15", "the area of a circle with radius 5", "the integral of x^2",
                "sin(x) + cos(x)", "the quadratic formula", "3^4 * 2^3", "log(100)"],
            2: ["a dragon", "the ocean", "time travel", "a lost civilization", "hope",
                "two strangers", "the stars", "a forgotten memory"],
            3: ["photosynthesis", "Albert Einstein", "World War II", "the Great Wall of China",
                "gravity", "the internet", "democracy", "DNA"],
            4: ["all humans are mortal", "climate change", "artificial intelligence",
                "democracy and autocracy", "this ethical dilemma", "we colonize Mars",
                "free will exists", "technology advances exponentially"]
        }
        
        data = []
        for _ in range(size):
            intent = random.randint(0, 4)
            task = random.randint(0, 2)  # 3 task types per intent for simplicity
            
            template = random.choice(templates[intent]['templates'])
            filler = random.choice(fillers[intent])
            
            if '{}' in template:
                if template.count('{}') == 2:
                    filler2 = random.choice(fillers[intent])
                    text = template.format(filler, filler2)
                else:
                    text = template.format(filler)
            else:
                text = template
                
            data.append({
                'text': text,
                'intent': intent,
                'task': task
            })
            
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        return item['text'], item['intent'], item['task']
