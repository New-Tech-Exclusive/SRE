
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from sre.reasoning_node import ReasoningNode
from sre.encoder import Encoder, SRETokenizer
from sre.datasets.reasoning_data import ReasoningDataset
from sre.utils.training_utils import safe_load_weights

def collate_fn(batch, tokenizer):
    """Collate function for reasoning dataset"""
    prompts, drafts, labels = zip(*batch)
    
    # Concatenate prompt + draft
    combined = [p + " " + d for p, d in zip(prompts, drafts)]
    
    # Tokenize
    input_ids = tokenizer.batch_encode(combined, max_length=512)
    labels = torch.tensor(labels, dtype=torch.float)
    
    return input_ids, labels

def train_reasoning(epochs=10, batch_size=16, lr=1e-4, save_every=5):
    print("="*50)
    print("Training Reasoning Node with Real Dataset")
    print("="*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Initialize tokenizer
    tokenizer = SRETokenizer()
    
    # Components
    encoder = Encoder(vocab_size=tokenizer.vocab_size, d_model=768, num_layers=4).to(device)
    reasoning_node = ReasoningNode(d_model=768).to(device)
    
    # Reload existing models if they exist
    if safe_load_weights(encoder, "checkpoints/encoder_latest.pt", device):
        print("✓ Loaded existing encoder weights")
    if safe_load_weights(reasoning_node, "checkpoints/reasoning_node_latest.pt", device):
        print("✓ Loaded existing reasoning_node weights")
    
    # Optimizer
    optimizer = optim.AdamW(
        list(encoder.parameters()) + list(reasoning_node.parameters()),
        lr=lr,
        weight_decay=0.01
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Loss (BCELoss since ReasoningNode outputs sigmoid)
    criterion = nn.BCELoss()
    
    # Dataset - Streaming-first with local backup
    train_dataset = ReasoningDataset(split='train', size=2000, prefer_stream=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, tokenizer)
    )
    
    # Training loop
    for epoch in range(epochs):
        encoder.train()
        reasoning_node.train()
        
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (input_ids, labels) in enumerate(pbar):
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # Encode
            encoded_seq = encoder(input_ids)
            
            # Extract last token embedding (batch_size, d_model)
            # Find the index of the last non-padding token
            # Assuming padding is 0 (vocab_size usually > 0) or we just take the last actual token
            # Since SRETokenizer padded with 0, let's find the last non-zero index
            
            mask = (input_ids != 0).long()
            last_indices = mask.sum(dim=1) - 1 # (batch_size,)
            last_indices = last_indices.clamp(min=0) # Safety
            
            # Gather: encoded_seq[batch_idx, last_idx, :]
            # We need to construct indices for gather
            batch_indices = torch.arange(input_ids.size(0), device=device)
            encoded = encoded_seq[batch_indices, last_indices, :]
            
            # Forward
            preds = reasoning_node(encoded).squeeze()
            
            # Loss
            loss = criterion(preds, labels)
            
            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(reasoning_node.parameters()),
                max_norm=1.0
            )
            optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            predicted = (preds > 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100*correct/total:.2f}%'
            })
        
        scheduler.step()
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100 * correct / total
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Loss: {avg_loss:.4f}")
        print(f"  Accuracy: {accuracy:.2f}%")
        print(f"  LR: {scheduler.get_last_lr()[0]:.6f}\n")
        
        # Save checkpoint
        if (epoch + 1) % save_every == 0:
            os.makedirs("checkpoints", exist_ok=True)
            torch.save({
                'epoch': epoch,
                'reasoning_node_state_dict': reasoning_node.state_dict(),
                'encoder_state_dict': encoder.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, f"checkpoints/reasoning_epoch_{epoch+1}.pt")
            print(f"✓ Saved checkpoint at epoch {epoch+1}\n")
    
    # Save final model
    torch.save(reasoning_node.state_dict(), "checkpoints/reasoning_node_latest.pt")
    print("\n" + "="*50)
    print("Reasoning Node Training Complete!")
    print("="*50)

if __name__ == "__main__":
    train_reasoning()
