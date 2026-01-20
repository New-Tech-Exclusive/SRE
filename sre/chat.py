
import sys
import os
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from sre.engine import SREEngine



def chat_loop():
    print("\n" + "="*60)
    print(" " * 15 + "SPARSE REASONING ENGINE")
    print(" " * 20 + "Chat Interface")
    print("="*60 + "\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print("Initializing SRE components...\n")
    
    # Initialize engine
    sre = SREEngine()
    sre = sre.to(device)
    sre.eval()
    
    # Load checkpoints
    print("Loading trained models:")
    from sre.utils.training_utils import safe_load_weights
    
    if safe_load_weights(sre.router, "checkpoints/router_latest.pt", device):
        print(f"✓ Loaded Router from checkpoints/router_latest.pt")
    
    if safe_load_weights(sre.encoder, "checkpoints/encoder_latest.pt", device):
        print(f"✓ Loaded Encoder from checkpoints/encoder_latest.pt")
        
    if safe_load_weights(sre.expert_critic_correct, "checkpoints/expert_critic_latest.pt", device):
        print(f"✓ Loaded ExpertCritic from checkpoints/expert_critic_latest.pt")
        
    if safe_load_weights(sre.expert_critic_struct, "checkpoints/expert_struct_latest.pt", device):
        print(f"✓ Loaded ExpertCritic from checkpoints/expert_struct_latest.pt")
        
    if safe_load_weights(sre.lang_node, "checkpoints/lang_node_latest.pt", device):
        print(f"✓ Loaded LangNode from checkpoints/lang_node_latest.pt")
        
    if safe_load_weights(sre.reasoning_node, "checkpoints/reasoning_node_latest.pt", device):
        print(f"✓ Loaded ReasoningNode from checkpoints/reasoning_node_latest.pt")
    
    print("\n" + "="*60)
    print("Ready! Type your prompts below.")
    print("Commands: 'exit' or 'quit' to exit, 'verbose' to toggle verbose mode")
    print("="*60 + "\n")
    
    verbose = False
    
    while True:
        try:
            user_input = input("\n🧠 You: ").strip()
            
            if not user_input:
                continue
                
            if user_input.lower() in ["exit", "quit", "q"]:
                print("\n👋 Goodbye!\n")
                break
            
            if user_input.lower() == "verbose":
                verbose = not verbose
                print(f"Verbose mode: {'ON' if verbose else 'OFF'}")
                continue
            
            print("\n⚙️  Generating...\n")
            
            with torch.no_grad():
                result = sre.forward(
                    user_input,
                    max_gen_length=100,
                    temperature=0.8,
                    verbose=verbose
                )
            
            print(f"🤖 SRE: {result['text']}")
            
            if verbose:
                print(f"\n📊 Metadata:")
                print(f"   Iterations: {result['iterations']}")
                print(f"   Final Score: {result['final_score']:.3f}")
                print(f"   Intent: {result['intent']}, Task: {result['task']}")
                print(f"   Validation: {'✓ PASS' if result['validation']['valid'] else '✗ FAIL'}")
                if not result['validation']['valid']:
                    print(f"   Violations: {result['validation']['violations']}")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            if verbose:
                import traceback
                traceback.print_exc()

if __name__ == "__main__":
    chat_loop()
