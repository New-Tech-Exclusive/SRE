#!/usr/bin/env python3
"""
Master script to prepare all SRE datasets using the local LLM.
"""
import sys
import os

sys.path.append(os.path.dirname(__file__))

from sre.data_prep.prepare_router import prepare_router_data
from sre.data_prep.prepare_experts import prepare_expert_data
from sre.data_prep.prepare_generation import prepare_generation_data
from sre.data_prep.prepare_reasoning import prepare_reasoning_data

def prepare_all(num_router_samples=100, num_expert_pairs=50, num_gen_examples=50, num_reason_examples=50):
    print("\n" + "="*70)
    print(" " * 20 + "SRE REAL DATA PREPARATION")
    print("="*70 + "\n")
    
    # 1. Router Data
    print("\nSTAGE 1: Preparing Router Data")
    prepare_router_data(num_samples=num_router_samples)
    
    # 2. Expert Data
    print("\nSTAGE 2: Preparing Expert Data")
    prepare_expert_data(num_pairs=num_expert_pairs)
    
    # 3. Generation Data
    print("\nSTAGE 3: Preparing Generation Data")
    prepare_generation_data(num_examples=num_gen_examples)
    
    # 4. Reasoning Data
    print("\nSTAGE 4: Preparing Reasoning Data")
    prepare_reasoning_data(num_examples=num_reason_examples)
    
    print("\n" + "="*70)
    print(" " * 25 + "DATA PREP COMPLETE!")
    print("="*70)
    print("\nAll processed datasets saved to data/processed/")
    print("Run 'python train_all.py' to start training with this new data!\n")

if __name__ == "__main__":
    # You can customize the sample counts here
    prepare_all()
