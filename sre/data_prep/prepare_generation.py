import sys
import os
import json
import random

# Add repo root to path
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from sre.utils.llm_client import LLMClient
from datasets import load_dataset

def prepare_generation_data(output_file: str = "data/processed/generation_data.json", num_examples: int = 50):
    client = LLMClient()
    
    print(f"Loading real instructions from Hugging Face (tatsu-lab/alpaca)...")
    dataset_hf = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
    
    dataset = []
    print(f"Generating generation data with constraints using local LLM... (Target: {num_examples} examples)")
    
    count = 0
    for item in dataset_hf:
        if count >= num_examples:
            break
            
        instruction = item['instruction']
        input_text = item['input']
        output_text = item['output']
        
        prompt_text = instruction
        if input_text:
            prompt_text += f"\nInput: {input_text}"
            
        llm_prompt = f"""
        Given the following instruction and its correct response, synthesize a set of 2-3 specific constraints (rules) that the response follows. 
        Include at least one "negative constraint" (e.g., "don't use the word 'X'").
        
        Instruction: "{prompt_text}"
        Response: "{output_text}"
        
        Return ONLY a JSON object:
        {{
            "constraints": {{
                "forbidden_words": ["word1", "word2"],
                "style": "description of style",
                "required_elements": ["element1", "element2"]
            }}
        }}
        """
        
        response = client.complete(llm_prompt, max_tokens=500)
        result = client.parse_json(response)
        
        if result and "constraints" in result:
            dataset.append({
                "prompt": prompt_text,
                "completion": output_text,
                "constraints": result["constraints"]
            })
            count += 1
            if count % 5 == 0:
                print(f"Processed {count}/{num_examples} examples...")
        
    abs_path = os.path.abspath(output_file)
    print(f"Saving to absolute path: {abs_path}")
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, 'w') as f:
        json.dump(dataset, f, indent=2)
    
    print(f"Done! Saved {len(dataset)} examples to {abs_path}")

if __name__ == "__main__":
    prepare_generation_data()
