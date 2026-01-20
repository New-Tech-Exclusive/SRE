import sys
import os
import json
import random

# Add repo root to path
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from sre.utils.llm_client import LLMClient
from datasets import load_dataset

def prepare_reasoning_data(output_file: str = "data/processed/reasoning_data.json", num_examples: int = 50):
    client = LLMClient()
    
    print(f"Loading real reasoning chains from Hugging Face (gsm8k)...")
    dataset_hf = load_dataset("gsm8k", "main", split="train", streaming=True)
    
    dataset = []
    print(f"Generating reasoning completion data using local LLM... (Target: {num_examples} chains)")
    
    count = 0
    for item in dataset_hf:
        if count >= num_examples:
            break
            
        prompt_text = item['question']
        rational = item['answer']
        
        llm_prompt = f"""
        Given the following reasoning chain (rationale), create an INCOMPLETE or CUT-OFF version that stops at a logical midpoint or is missing the final conclusion.
        
        Rationale: "{rational}"
        
        Return ONLY a JSON object:
        {{
            "incomplete_rationale": "your_incomplete_version"
        }}
        """
        
        response = client.complete(llm_prompt, max_tokens=1000)
        result = client.parse_json(response)
        
        if result and "incomplete_rationale" in result:
            # Add complete example
            dataset.append({
                "prompt": prompt_text,
                "draft": rational,
                "is_complete": 1.0
            })
            # Add incomplete example
            dataset.append({
                "prompt": prompt_text,
                "draft": result["incomplete_rationale"],
                "is_complete": 0.0
            })
            count += 1
            if count % 5 == 0:
                print(f"Processed {count}/{num_examples} chains...")
        
    abs_path = os.path.abspath(output_file)
    print(f"Saving to absolute path: {abs_path}")
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, 'w') as f:
        json.dump(dataset, f, indent=2)
    
    print(f"Done! Saved {len(dataset)} examples to {abs_path}")

if __name__ == "__main__":
    prepare_reasoning_data()
