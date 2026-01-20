import sys
import os
import json
import random
from typing import List

# Add repo root to path
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from sre.utils.llm_client import LLMClient
from datasets import load_dataset

def prepare_router_data(output_file: str = "data/processed/router_data.json", num_samples: int = 2000):
    client = LLMClient()
    
    print(f"Loading real text from Hugging Face (ag_news)...")
    dataset_hf = load_dataset("ag_news", split="train", streaming=True)
    
    categories = ["coding", "math", "creative_writing", "factual_qa", "reasoning"]
    dataset = []
    
    print(f"Generating real router data using local LLM... (Target: {num_samples} total samples)")
    
    count = 0
    for item in dataset_hf:
        if count >= num_samples:
            break
            
        text = item['text']
        
        prompt = f"""
        Classify the following text segment into one of these SRE categories: 
        {categories}
        
        Text: "{text}"
        
        Return ONLY a JSON object: 
        {{
            "category": "category_name",
            "reason": "brief reason why"
        }}
        """
        
        response = client.complete(prompt)
        result = client.parse_json(response)
        
        if result and "category" in result:
            category_name = result["category"].lower().replace(" ", "_")
            if category_name in categories:
                intent_idx = categories.index(category_name)
                dataset.append({
                    "text": text,
                    "intent": intent_idx,
                    "task": random.randint(0, 2)
                })
                count += 1
                if count % 10 == 0:
                    print(f"Processed {count}/{num_samples} samples...")
            else:
                # Fallback or retry logic could go here
                pass
        
    abs_path = os.path.abspath(output_file)
    print(f"Saving to absolute path: {abs_path}")
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, 'w') as f:
        json.dump(dataset, f, indent=2)
    
    print(f"Done! Saved {len(dataset)} examples to {abs_path}")

if __name__ == "__main__":
    prepare_router_data()
