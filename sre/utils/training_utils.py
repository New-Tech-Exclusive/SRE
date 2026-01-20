
import os
import torch
import torch.nn as nn
from typing import Optional

def safe_load_weights(model: nn.Module, checkpoint_path: str, device: torch.device) -> bool:
    """
    Safely load weights into a model, checking for architecture mismatches.
    
    Args:
        model: The PyTorch model to load weights into
        checkpoint_path: Path to the .pt file
        device: Device to load onto
        
    Returns:
        bool: True if weights were loaded successfully, False otherwise
    """
    if not os.path.exists(checkpoint_path):
        return False
        
    try:
        state_dict = torch.load(checkpoint_path, map_location=device)
        
        # Determine if it's a full checkpoint or just a state dict
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        elif isinstance(state_dict, dict) and "state_dict" in state_dict:
            # Handle variations in naming
            state_dict = state_dict["state_dict"]
            
        # Compare keys
        model_keys = set(model.state_dict().keys())
        ckpt_keys = set(state_dict.keys())
        
        # Check if keys are compatible
        # We allow checkpoints to have EXTRA keys (e.g. from older versions), 
        # but all REQUIRED model keys must be present.
        missing_keys = model_keys - ckpt_keys
        unexpected_keys = ckpt_keys - model_keys
        
        if missing_keys:
            print(f"⚠️ Architecture mismatch for {os.path.basename(checkpoint_path)}!")
            print(f"   Missing keys: {list(missing_keys)[:5]}... ({len(missing_keys)} total)")
            if unexpected_keys:
                print(f"   Unexpected keys: {list(unexpected_keys)[:5]}... ({len(unexpected_keys)} total)")
            print(f"   Starting training for this component from scratch.")
            return False
            
        # If we got here, all model keys are present in the checkpoint
        model.load_state_dict(state_dict, strict=False)
        return True
        
    except Exception as e:
        print(f"⚠️ Error loading {checkpoint_path}: {e}")
        return False
