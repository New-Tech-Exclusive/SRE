import sys
import os
import json
import random

# Add repo root to path
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from sre.utils.llm_client import LLMClient
from datasets import load_dataset

def prepare_expert_data(output_file: str = "data/processed/expert_data.json", num_pairs: int = 50):
    client = LLMClient()
    
    print(f"Loading real Q&A from Hugging Face (gsm8k)...")
    dataset_hf = load_dataset("gsm8k", "main", split="train", streaming=True)
    
    dataset = []
    print(f"Generating real expert data using local LLM... (Target: {num_pairs} pairs)")
    
    count = 0
    for item in dataset_hf:
        if count >= num_pairs:
            break
            
        question = item['question']
        correct_answer = item['answer']
        
        prompt = f"""
        Given the following math question and correct answer, generate a PLAUSIBLE but INCORRECT answer that contains a logical or arithmetic error.
        
        Question: "{question}"
        Correct Answer: "{correct_answer}"
        
        Return ONLY a JSON object:
        {{
            "incorrect": "your_plausible_incorrect_answer"
        }}
        """
        
        response = client.complete(prompt, max_tokens=1000)
        result = client.parse_json(response)
        
        if result and "incorrect" in result:
            dataset.append({
                "question": question,
                "correct": correct_answer,
                "incorrect": result["incorrect"]
            })
            count += 1
            if count % 5 == 0:
                print(f"Processed {count}/{num_pairs} pairs...")
        
    abs_path = os.path.abspath(output_file)
    print(f"Saving to absolute path: {abs_path}")
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, 'w') as f:
        json.dump(dataset, f, indent=2)
    
    print(f"Done! Saved {len(dataset)} pairs to {abs_path}")

if __name__ == "__main__":
    prepare_expert_data()
