
import torch
import torch.nn as nn
import re
from typing import Dict, Any, List

class RewardSystem:
    """
    Heuristic Reward System for SRE.
    Implements Language Sanity, Structural, and Semantic rewards.
    """
    
    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer
        
    def calculate_rewards(self, prompt: str, output: str, task_hint: str = "generation") -> Dict[str, float]:
        """
        Calculate composite reward score.
        
        Args:
            prompt: User input
            output: Model generation
            task_hint: Type of task (generation, reasoning, json, etc)
            
        Returns:
            Dict containing individual component scores and total 'reward'
        """
        sanity_score = self.language_sanity(output)
        struct_score = self.structural_reward(output, task_hint)
        semantic_score = self.semantic_alignment(prompt, output)
        
        # Weighted sum (can be tuned)
        # Sanity is a precondition, so it effectively gates the others
        # If sanity < 0, we penalize heavily
        
        total_reward = sanity_score + struct_score + semantic_score
        
        return {
            "total": total_reward,
            "components": {
                "sanity": sanity_score,
                "structure": struct_score,
                "semantic": semantic_score
            }
        }
    
    # ==========================================
    # A. Language Sanity (Cheap, Fast)
    # ==========================================
    def language_sanity(self, text: str) -> float:
        score = 0.0
        
        # 1. UTF-8 Validity
        try:
            text.encode('utf-8')
        except UnicodeEncodeError:
            return -10.0 # Heavy penalty for invalid encoding
            
        if not text.strip():
            return -5.0 # Empty output penalty
            
        # 2. Entropy Collapse / Repetition
        # Simple heuristic: penalize if one char repeats too much
        # e.g. "aaaaa" or "......"
        if len(text) > 10:
            # Check for single character repetition
            chars = list(text)
            max_rept = 0
            curr_rept = 1
            for i in range(1, len(chars)):
                if chars[i] == chars[i-1]:
                    curr_rept += 1
                else:
                    max_rept = max(max_rept, curr_rept)
                    curr_rept = 1
            max_rept = max(max_rept, curr_rept)
            
            if max_rept > 10: # More than 10 same chars in a row
                score -= 2.0
                
            # Check for word repetition (simple 1-gram)
            words = text.split()
            if len(words) > 5:
                unique_words = set(words)
                ratio = len(unique_words) / len(words)
                if ratio < 0.2: # Very low lexical diversity
                    score -= 3.0
        
        # 3. Rare tokens / Gibberish check
        # Heuristic: average word length. Real language is usually 4-7. 
        # Gibberish often has very long strings of attached chars.
        words = text.split()
        if words:
            avg_len = sum(len(w) for w in words) / len(words)
            if avg_len > 15: # "supercalifragilistic..."
                score -= 2.0
            if avg_len < 2: # "a b c d e"
                score -= 0.5 
                
        return score

    # ==========================================
    # B. Structural Reward (Task-Aware)
    # ==========================================
    def structural_reward(self, text: str, task_hint: str) -> float:
        score = 0.0
        
        # Numbered list detection
        # "1.", "(1)", "1)"
        has_list = bool(re.search(r'\b\d+[\.\)\:]\s', text))
        
        # JSON detection
        has_json_brackets = ('{' in text and '}' in text) or ('[' in text and ']' in text)
        
        if "tips" in task_hint or "list" in task_hint or "steps" in task_hint:
            if has_list:
                score += 1.0
            else:
                score -= 0.5
                
        if "json" in task_hint or "code" in task_hint:
            if has_json_brackets:
                score += 1.0
            if "```" in text: # Markdown code block
                score += 0.5
                
        # Explanation / General text
        # Reward sentence boundaries (capital letter start, punctuation end)
        if len(text) > 0:
            sentences = re.split(r'[.!?]+', text)
            valid_sentences = 0
            for s in sentences:
                s = s.strip()
                if not s: continue
                if s[0].isupper():
                    valid_sentences += 1
            
            if valid_sentences > 0:
                score += 0.5 * min(valid_sentences, 3) # Cap at 1.5
                
        return score

    # ==========================================
    # C. Semantic Alignment (Weak)
    # ==========================================
    def semantic_alignment(self, prompt: str, output: str) -> float:
        score = 0.0
        
        prompt_words = set(prompt.lower().split())
        output_words = set(output.lower().split())
        
        # 1. Keyword overlap
        # We generally expect SOME overlap (reused entities), but not 100% (parroting)
        overlap = prompt_words.intersection(output_words)
        if len(overlap) > 0:
            score += 0.5
            
        # 2. Length proportionality
        # If prompt is long, output usually shouldn't be 1 token.
        # If prompt is short ("Hi"), output shouldn't be 1000 tokens.
        
        l_p = len(prompt)
        l_o = len(output)
        
        if l_p > 0:
            ratio = l_o / l_p
            if 0.2 < ratio < 5.0: # Reasonable expansion factor
                score += 0.5
            elif ratio > 20.0 or ratio < 0.05:
                score -= 1.0 # Penalize extreme length mismatch
                
        return score
