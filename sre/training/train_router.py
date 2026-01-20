
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from sre.router import Router
from sre.encoder import Encoder, SRETokenizer
from sre.datasets.router_data import RouterDataset
from sre.utils.training_utils import safe_load_weights

def collate_fn(batch, tokenizer):
    """Collate function for router dataset"""
    texts, intents, tasks = zip(*batch)
    
    # Tokenize
    input_ids = tokenizer.batch_encode(list(texts), max_length=256)
    intents = torch.tensor(intents, dtype=torch.long)
    tasks = torch.tensor(tasks, dtype=torch.long)
    
    return input_ids, intents, tasks

def train_router(epochs=100, batch_size=16, lr=1e-4, save_every=5):
    print("="*50)
    print("Training Router with Real Dataset")
    print("="*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Initialize tokenizer
    tokenizer = SRETokenizer()
    
    # Components
    encoder = Encoder(vocab_size=tokenizer.vocab_size, d_model=768, num_layers=4).to(device)
    router = Router(d_model=768, num_intents=5, num_tasks=3).to(device)
    
    # Reload existing models if they exist
    if safe_load_weights(encoder, "checkpoints/encoder_latest.pt", device):
        print("✓ Loaded existing encoder weights")
    if safe_load_weights(router, "checkpoints/router_latest.pt", device):
        print("✓ Loaded existing router weights")
    
    # Optimizer
    optimizer = optim.AdamW(
        list(encoder.parameters()) + list(router.parameters()), 
        lr=lr, 
        weight_decay=0.01
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Loss
    criterion = nn.CrossEntropyLoss()
    
    # Dataset - Streaming-first with local backup
    train_dataset = RouterDataset(split='train', size=2000, prefer_stream=True)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, tokenizer)
    )
    
    # Training loop
    router.train()
    encoder.train()
    
    for epoch in range(epochs):
        total_loss = 0
        correct_intent = 0
        correct_task = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (inputs, intent_labels, task_labels) in enumerate(pbar):
            inputs = inputs.to(device)
            intent_labels = intent_labels.to(device)
            task_labels = task_labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward
            encoded = encoder(inputs)
            intent_logits, task_logits = router(encoded)
            
            # Loss
            loss_intent = criterion(intent_logits, intent_labels)
            loss_task = criterion(task_logits, task_labels)
            loss = loss_intent + loss_task
            
            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(router.parameters()), 
                max_norm=1.0
            )
            optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            _, intent_pred = torch.max(intent_logits, 1)
            _, task_pred = torch.max(task_logits, 1)
            correct_intent += (intent_pred == intent_labels).sum().item()
            correct_task += (task_pred == task_labels).sum().item()
            total += intent_labels.size(0)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'intent_acc': f'{100*correct_intent/total:.2f}%',
                'task_acc': f'{100*correct_task/total:.2f}%'
            })
        
        scheduler.step()
        
        avg_loss = total_loss / len(train_loader)
        intent_acc = 100 * correct_intent / total
        task_acc = 100 * correct_task / total
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Loss: {avg_loss:.4f}")
        print(f"  Intent Accuracy: {intent_acc:.2f}%")
        print(f"  Task Accuracy: {task_acc:.2f}%")
        print(f"  LR: {scheduler.get_last_lr()[0]:.6f}\n")
        
        # Save checkpoint
        if (epoch + 1) % save_every == 0:
            os.makedirs("checkpoints", exist_ok=True)
            torch.save({
                'epoch': epoch,
                'router_state_dict': router.state_dict(),
                'encoder_state_dict': encoder.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, f"checkpoints/router_epoch_{epoch+1}.pt")
            print(f"✓ Saved checkpoint at epoch {epoch+1}\n")
    
    # Save final model
    torch.save(router.state_dict(), "checkpoints/router_latest.pt")
    torch.save(encoder.state_dict(), "checkpoints/encoder_latest.pt")
    print("\n" + "="*50)
    print("Router Training Complete!")
    print("="*50)

if __name__ == "__main__":
    train_router()
