
import sys
import os

# Ensure repo root is in path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from sre.engine import SREEngine

def main():
    print("Initializing Sparse Reasoning Engine...")
    sre = SREEngine()
    
    prompt = "Explain quantum gravity"
    print(f"Input Prompt: {prompt}")
    
    output = sre.run(prompt)
    print(f"Engine Output: {output}")
    
    print("\nTest Complete.")

if __name__ == "__main__":
    main()
