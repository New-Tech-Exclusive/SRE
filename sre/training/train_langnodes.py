
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from sre.lang_nodes import LangNode
from sre.encoder import SRETokenizer
from sre.datasets.generation_data import GenerationDataset
from sre.utils.training_utils import safe_load_weights

def collate_fn(batch, tokenizer):
    """Collate function for generation dataset"""
    prompts, completions, constraints_list = zip(*batch)
    
    # Tokenize prompts and completions
    prompt_ids = tokenizer.batch_encode(list(prompts), max_length=256)
    completion_ids = tokenizer.batch_encode(list(completions), max_length=512)
    
    # For constraint penalty, check if forbidden words are in completion
    forbidden_penalties = []
    for completion, constraints in zip(completions, constraints_list):
        penalty = 0.0
        if 'forbidden_words' in constraints:
            for word in constraints['forbidden_words']:
                if word.lower() in completion.lower():
                    penalty += 1.0
        forbidden_penalties.append(penalty)
    
    forbidden_penalties = torch.tensor(forbidden_penalties, dtype=torch.float)
    
    return prompt_ids, completion_ids, forbidden_penalties

def train_langnodes(epochs=10, batch_size=4, lr=1e-4, lambda_constraint=0.1, save_every=5):
    print("="*50)
    print("Training LangNodes with Real Dataset")
    print("="*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Initialize tokenizer
    tokenizer = SRETokenizer()
    
    # Model
    lang_node = LangNode(vocab_size=tokenizer.vocab_size, d_model=768, num_layers=6).to(device)
    
    # Reload existing model if it exists
    if safe_load_weights(lang_node, "checkpoints/lang_node_latest.pt", device):
        print("✓ Loaded existing LangNode weights")
    
    # Optimizer
    optimizer = optim.AdamW(lang_node.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Loss
    criterion_ce = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
    
    # Dataset
    train_dataset = GenerationDataset(split='train', size=2000)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, tokenizer)
    )
    
    # Training loop
    for epoch in range(epochs):
        lang_node.train()
        
        total_loss = 0
        total_ntp_loss = 0
        total_constraint_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (prompt_ids, completion_ids, forbidden_penalties) in enumerate(pbar):
            prompt_ids = prompt_ids.to(device)
            completion_ids = completion_ids.to(device)
            forbidden_penalties = forbidden_penalties.to(device)
            
            optimizer.zero_grad()
            
            # Concatenate prompt and completion for teacher forcing
            # Input: [prompt, completion[:-1]]
            # Target: [completion]
            input_seq = torch.cat([prompt_ids, completion_ids[:, :-1]], dim=1)
            target_seq = completion_ids
            
            # Forward
            logits = lang_node(input_seq)
            
            # Extract logits corresponding to completion
            # Logit at index i predicts token at index i+1
            # We want to predict completion_ids[0] which is at input_seq[prompt_len]
            # So we need logit at input_seq[prompt_len - 1]
            prompt_len = prompt_ids.shape[1]
            completion_logits = logits[:, prompt_len - 1:, :]
            
            # Reshape for loss
            batch_size, seq_len, vocab_size = completion_logits.shape
            loss_logits = completion_logits.reshape(-1, vocab_size)
            loss_targets = target_seq.reshape(-1)
            
            # Next-token prediction loss
            ntp_loss = criterion_ce(loss_logits, loss_targets)
            
            # Constraint penalty: penalize if model generates forbidden tokens
            # Simple version: use the forbidden_penalties from dataset
            constraint_penalty = forbidden_penalties.mean()
            
            # Combined loss
            loss = ntp_loss + lambda_constraint * constraint_penalty
            
            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lang_node.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            total_ntp_loss += ntp_loss.item()
            total_constraint_loss += constraint_penalty.item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'ntp': f'{ntp_loss.item():.4f}',
                'constraint': f'{constraint_penalty.item():.4f}'
            })
        
        scheduler.step()
        
        avg_loss = total_loss / len(train_loader)
        avg_ntp = total_ntp_loss / len(train_loader)
        avg_constraint = total_constraint_loss / len(train_loader)
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Total Loss: {avg_loss:.4f}")
        print(f"  NTP Loss: {avg_ntp:.4f}")
        print(f"  Constraint Loss: {avg_constraint:.4f}")
        print(f"  LR: {scheduler.get_last_lr()[0]:.6f}\n")
        
        # Save checkpoint
        if (epoch + 1) % save_every == 0:
            os.makedirs("checkpoints", exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': lang_node.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, f"checkpoints/langnode_epoch_{epoch+1}.pt")
            print(f"✓ Saved checkpoint at epoch {epoch+1}\n")
    
    # Save final model
    torch.save(lang_node.state_dict(), "checkpoints/lang_node_latest.pt")
    print("\n" + "="*50)
    print("LangNode Training Complete!")
    print("="*50)

if __name__ == "__main__":
    train_langnodes()
