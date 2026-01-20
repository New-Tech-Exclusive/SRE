
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from sre.critics import ExpertCritic
from sre.encoder import Encoder, SRETokenizer
from sre.datasets.expert_data import ExpertDataset
from sre.utils.training_utils import safe_load_weights

def collate_fn(batch, tokenizer):
    """Collate function for expert dataset"""
    questions, correct_answers, incorrect_answers = zip(*batch)
    
    # Concatenate Q+A for encoding
    good_texts = [q + " " + a for q, a in zip(questions, correct_answers)]
    bad_texts = [q + " " + a for q, a in zip(questions, incorrect_answers)]
    
    # Tokenize
    good_ids = tokenizer.batch_encode(good_texts, max_length=512)
    bad_ids = tokenizer.batch_encode(bad_texts, max_length=512)
    
    return good_ids, bad_ids

def train_experts(epochs=10, batch_size=8, lr=1e-4, margin=0.5, save_every=5):
    print("="*50)
    print("Training Expert Critics with Real Dataset")
    print("="*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Initialize tokenizer
    tokenizer = SRETokenizer()
    
    # Components
    encoder = Encoder(vocab_size=tokenizer.vocab_size, d_model=768, num_layers=4).to(device)
    critic_correct = ExpertCritic(d_model=768, critic_type="correctness").to(device)
    critic_struct = ExpertCritic(d_model=768, critic_type="structure").to(device)
    
    # Reload existing models if they exist
    if safe_load_weights(encoder, "checkpoints/encoder_latest.pt", device):
        print("✓ Loaded existing encoder weights")
    if safe_load_weights(critic_correct, "checkpoints/expert_critic_latest.pt", device):
        print("✓ Loaded existing expert_critic weights")
    if safe_load_weights(critic_struct, "checkpoints/expert_struct_latest.pt", device):
        print("✓ Loaded existing expert_struct weights")
    
    # Optimizer
    params = list(encoder.parameters()) + list(critic_correct.parameters()) + list(critic_struct.parameters())
    optimizer = optim.AdamW(params, lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Contrastive Loss: MarginRankingLoss
    criterion = nn.MarginRankingLoss(margin=margin)
    
    # Dataset
    train_dataset = ExpertDataset(split='train', size=2000)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, tokenizer)
    )
    
    # Training loop
    for epoch in range(epochs):
        encoder.train()
        critic_correct.train()
        critic_struct.train()
        
        total_loss = 0
        correct_rankings = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (good_ids, bad_ids) in enumerate(pbar):
            good_ids = good_ids.to(device)
            bad_ids = bad_ids.to(device)
            
            optimizer.zero_grad()
            
            # Encode both
            good_enc = encoder(good_ids).mean(dim=1)
            bad_enc = encoder(bad_ids).mean(dim=1)
            
            # Score with both critics
            score_good_correct = critic_correct.evaluate(good_enc)
            score_bad_correct = critic_correct.evaluate(bad_enc)
            
            score_good_struct = critic_struct.evaluate(good_enc)
            score_bad_struct = critic_struct.evaluate(bad_enc)
            
            # Target: good should rank higher (target = 1)
            target = torch.ones_like(score_good_correct)
            
            # Combined loss
            loss_correct = criterion(score_good_correct, score_bad_correct, target)
            loss_struct = criterion(score_good_struct, score_bad_struct, target)
            loss = loss_correct + loss_struct
            
            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            correct_rankings += ((score_good_correct > score_bad_correct).float().mean().item() + 
                                (score_good_struct > score_bad_struct).float().mean().item()) / 2
            total += 1
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'ranking_acc': f'{100*correct_rankings/total:.2f}%'
            })
        
        scheduler.step()
        
        avg_loss = total_loss / len(train_loader)
        ranking_acc = 100 * correct_rankings / total
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Loss: {avg_loss:.4f}")
        print(f"  Ranking Accuracy: {ranking_acc:.2f}%")
        print(f"  LR: {scheduler.get_last_lr()[0]:.6f}\n")
        
        # Save checkpoint
        if (epoch + 1) % save_every == 0:
            os.makedirs("checkpoints", exist_ok=True)
            torch.save({
                'epoch': epoch,
                'critic_correct_state_dict': critic_correct.state_dict(),
                'critic_struct_state_dict': critic_struct.state_dict(),
                'encoder_state_dict': encoder.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, f"checkpoints/experts_epoch_{epoch+1}.pt")
            print(f"✓ Saved checkpoint at epoch {epoch+1}\n")
    
    # Save final models
    torch.save(critic_correct.state_dict(), "checkpoints/expert_critic_latest.pt")
    torch.save(critic_struct.state_dict(), "checkpoints/expert_struct_latest.pt")
    torch.save(encoder.state_dict(), "checkpoints/encoder_latest.pt")
    print("\n" + "="*50)
    print("Expert Critics Training Complete!")
    print("="*50)

if __name__ == "__main__":
    train_experts()
