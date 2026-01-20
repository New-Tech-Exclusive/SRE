
import torch
import torch.nn as nn
from typing import Optional, Dict

from .encoder import Encoder, SRETokenizer
from .router import Router
from .critics import ExpertCritic, ReasoningCritic
from .constraints import ConstraintPack
from .lang_nodes import LangNode
from .reasoning_node import ReasoningNode
from .decoder import Decoder

class SREEngine(nn.Module):
    def __init__(self, vocab_size: int = 50257, d_model: int = 768, 
                 num_intents: int = 5, num_tasks: int = 3,
                 max_iterations: int = 3):
        super().__init__()
        self.tokenizer = SRETokenizer()
        self.vocab_size = self.tokenizer.vocab_size
        self.max_iterations = max_iterations
        
        # Core components
        self.encoder = Encoder(vocab_size=self.vocab_size, d_model=d_model)
        self.router = Router(d_model=d_model, num_intents=num_intents, num_tasks=num_tasks)
        
        # Critics
        self.expert_critic_correct = ExpertCritic(d_model=d_model, critic_type="correctness")
        self.expert_critic_struct = ExpertCritic(d_model=d_model, critic_type="structure")
        self.reasoning_critic = ReasoningCritic(d_model=d_model)
        
        # Generation
        self.lang_node = LangNode(vocab_size=self.vocab_size, d_model=d_model)
        
        # Structure Check
        self.reasoning_node = ReasoningNode(d_model=d_model)
        
        self.decoder = Decoder(tokenizer=self.tokenizer)
        
    def forward(self, text_input: str, max_gen_length: int = 100, 
                temperature: float = 0.8, verbose: bool = False) -> Dict:
        """
        Full SRE generation loop with iterative refinement.
        
        Returns:
            dict with 'text', 'iterations', 'final_score', etc.
        """
        # 1. Encode input
        input_ids = torch.tensor([self.tokenizer.encode(text_input)]).to(next(self.parameters()).device)
        encoded = self.encoder(input_ids)
        
        # 2. Route to determine intent/task
        intent_logits, task_logits = self.router(encoded)
        intent = torch.argmax(intent_logits, dim=1)
        task = torch.argmax(task_logits, dim=1)
        
        if verbose:
            print(f"Intent: {intent.item()}, Task: {task.item()}")
        
        # 3. Critics Evaluation (on prompt)
        encoded_pooled = encoded.mean(dim=1)
        score_correct = torch.sigmoid(self.expert_critic_correct.evaluate(encoded_pooled))
        score_struct = torch.sigmoid(self.expert_critic_struct.evaluate(encoded_pooled))
        score_reason = torch.sigmoid(self.reasoning_critic.evaluate(encoded_pooled))
        
        # 4. Build Constraints
        constraints = ConstraintPack()
        if score_struct.item() < 0.5:
            constraints.add_constraint("structure", "strict")
        if score_correct.item() < 0.5:
            constraints.add_constraint("correctness", "high")
            
        # Create constraint vector (simple aggregation for now)
        constraint_vector = torch.cat([
            score_correct, score_struct, score_reason
        ], dim=1)  # (batch, 3)
        
        # Pad to d_model
        constraint_vector = torch.nn.functional.pad(
            constraint_vector, 
            (0, self.encoder.d_model - constraint_vector.shape[1])
        )
        
        # 5. Iterative Generation Loop
        best_output = None
        best_score = 0.0
        
        for iteration in range(self.max_iterations):
            if verbose:
                print(f"\n--- Iteration {iteration + 1} ---")
            
            # Generate
            generated_ids = self.lang_node.generate(
                input_ids, 
                max_length=max_gen_length,
                temperature=temperature,
                constraint_vector=constraint_vector
            )
            
            # Encode generated output
            gen_encoded = self.encoder(generated_ids)
            gen_pooled = gen_encoded.mean(dim=1)
            
            # Evaluate with Reasoning Node
            validity_score = self.reasoning_node(gen_pooled).item()
            
            if verbose:
                print(f"Validity Score: {validity_score:.3f}")
            
            # Keep best output
            if validity_score > best_score:
                best_score = validity_score
                best_output = generated_ids
            
            # Stop if good enough
            if validity_score > 0.8:
                if verbose:
                    print("✓ Output meets quality threshold")
                break
            
            # Adjust constraints for next iteration
            if validity_score < 0.5:
                temperature = max(0.5, temperature - 0.1)  # Make more conservative
        
        # 6. Decode final output
        if best_output is not None:
            # Remove prompt tokens
            output_only = best_output[0, input_ids.shape[1]:].tolist()
            decoded_text = self.tokenizer.decode(output_only)
        else:
            decoded_text = "[Generation failed]"
        
        # 7. Validate
        validation = self.decoder.validate(
            decoded_text,
            required_elements=constraints.required_elements,
            forbidden_patterns=constraints.forbidden_patterns
        )
        
        return {
            'text': decoded_text,
            'full_text': text_input + " " + decoded_text,
            'iterations': iteration + 1,
            'final_score': best_score,
            'validation': validation,
            'intent': intent.item(),
            'task': task.item()
        }

    def run(self, text_input: str, **kwargs):
        """Convenience method for inference"""
        result = self.forward(text_input, **kwargs)
        return result['full_text']
