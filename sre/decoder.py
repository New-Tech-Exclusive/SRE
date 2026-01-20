from typing import List

class Decoder:
    """
    Enhanced decoder with proper formatting and validation.
    """
    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer
        
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text"""
        if self.tokenizer:
            return self.tokenizer.decode(token_ids)
        else:
            # Fallback
            return f"Decoded sequence of length {len(token_ids)}"

    def validate(self, text: str, required_elements: List[str] = None, 
                 forbidden_patterns: List[str] = None) -> dict:
        """
        Comprehensive validation against constraints.
        
        Returns:
            dict with 'valid' (bool) and 'violations' (list)
        """
        violations = []
        
        # Check required elements
        if required_elements:
            for req in required_elements:
                if req not in text:
                    violations.append(f"Missing required element: {req}")
        
        # Check forbidden patterns
        if forbidden_patterns:
            for pattern in forbidden_patterns:
                if pattern.lower() in text.lower():
                    violations.append(f"Contains forbidden pattern: {pattern}")
        
        # Check for common AI phrases (if constraint specified)
        ai_phrases = ["as an ai", "i am an ai", "i cannot", "i don't have the ability"]
        for phrase in ai_phrases:
            if phrase in text.lower():
                violations.append(f"Contains AI phrase: {phrase}")
        
        # Check basic quality
        if len(text.strip()) == 0:
            violations.append("Empty output")
        
        if text.endswith(("...", "and", "but", "or", ",")):
            violations.append("Incomplete sentence")
        
        return {
            'valid': len(violations) == 0,
            'violations': violations,
            'text': text
        }
    
    def format_output(self, text: str, format_type: str = 'plain') -> str:
        """Format output according to type"""
        if format_type == 'code':
            # Ensure code is properly formatted
            if not text.strip().startswith('```') and '\n' in text:
                return f"```\n{text}\n```"
        elif format_type == 'markdown':
            # Basic markdown formatting
            return text
        
        return text.strip()
