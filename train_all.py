#!/usr/bin/env python3
"""
Master training script for SRE
Trains all components in sequence
"""
import sys
import os
import argparse

sys.path.append(os.path.dirname(__file__))

def train_all(epochs_router=10, epochs_experts=10, epochs_langnode=10, epochs_reasoning=10):
    """Train all SRE components"""
    print("\n" + "="*70)
    print(" " * 20 + "SRE FULL TRAINING PIPELINE")
    print("="*70 + "\n")
    
    # 1. Train Router
    print("\n" + "─"*70)
    print("STAGE 1/4: Training Router")
    print("─"*70 + "\n")
    from sre.training.train_router import train_router
    train_router(epochs=epochs_router)
    
    # 2. Train Experts
    print("\n" + "─"*70)
    print("STAGE 2/4: Training Expert Critics")
    print("─"*70 + "\n")
    from sre.training.train_experts import train_experts
    train_experts(epochs=epochs_experts)
    
    # 3. Train LangNodes
    print("\n" + "─"*70)
    print("STAGE 3/4: Training LangNodes (Generator)")
    print("─"*70 + "\n")
    from sre.training.train_langnodes import train_langnodes
    train_langnodes(epochs=epochs_langnode)
    
    # 4. Train Reasoning Node
    print("\n" + "─"*70)
    print("STAGE 4/4: Training Reasoning Node")
    print("─"*70 + "\n")
    from sre.training.train_reasoning import train_reasoning
    train_reasoning(epochs=epochs_reasoning)
    
    print("\n" + "="*70)
    print(" " * 25 + "TRAINING COMPLETE!")
    print("="*70)
    print("\nAll models saved to checkpoints/")
    print("Run 'python sre/chat.py' to start chatting!\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train all SRE components")
    parser.add_argument("--epochs-router", type=int, default=10, help="Epochs for router")
    parser.add_argument("--epochs-experts", type=int, default=10, help="Epochs for experts")
    parser.add_argument("--epochs-langnode", type=int, default=10, help="Epochs for langnode")
    parser.add_argument("--epochs-reasoning", type=int, default=10, help="Epochs for reasoning")
    parser.add_argument("--quick", action="store_true", help="Quick training (2 epochs each)")
    
    args = parser.parse_args()
    
    if args.quick:
        epochs = 2
        train_all(epochs, epochs, epochs, epochs)
    else:
        train_all(
            args.epochs_router,
            args.epochs_experts,
            args.epochs_langnode,
            args.epochs_reasoning
        )
