import requests
import json
from typing import List, Dict, Any, Optional

class LLMClient:
    """
    Client for interacting with a local LLM server (e.g., LM Studio).
    Assumes OpenAI-compatible API running on specified port.
    """
    def __init__(self, host: str = "http://localhost", port: int = 9134):
        self.base_url = f"{host}:{port}/v1"
        self.headers = {"Content-Type": "application/json"}

    def complete(self, prompt: str, system_prompt: str = "You are a helpful assistant specialized in data parsing and classification.", 
                 temperature: float = 0.1, max_tokens: int = 500) -> str:
        """
        Get a completion from the local LLM.
        """
        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        try:
            response = requests.post(f"{self.base_url}/chat/completions", headers=self.headers, data=json.dumps(payload))
            response.raise_for_status()
            result = response.json()
            return result['choices'][0]['message']['content'].strip()
        except Exception as e:
            print(f"Error communicating with local LLM: {e}")
            return ""

    def parse_json(self, text: str) -> Optional[Any]:
        """
        Attempt to extract and parse JSON from the LLM's response.
        Handles Markdown code blocks and common control character issues.
        """
        try:
            # 1. Clean up potential Markdown wrappers
            text = text.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()
            
            # 2. Try strict parsing first
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
                
            # 3. Handle unescaped control characters (newlines) inside strings
            # This logic iteratively attempts to fix common "bad string" issues
            import re
            
            # Replace actual newlines/tabs with escaped versions if they appear to be inside the structure
            # A simple heuristic: remove raw newlines not strictly part of formatting
            # Note: This is imperfect but helps with simple LLM outputs
            clean_text = text.replace('\n', '\\n').replace('\t', '\\t').replace('\r', '')
            
            # Sometimes LLMs output Control Characters like 0x0A (newline) directly
            # `json.loads(..., strict=False)` helps with some, but manual cleanup is often needed for "Invalid control character"
            
            return json.loads(text, strict=False)
            
        except Exception as e:
            # Last ditch: try finding the first { and last }
            try:
                start = text.find('{')
                end = text.rfind('}') + 1
                if start != -1 and end != -1:
                    raw_json = text[start:end]
                    # Attempt to sanitize unescaped newlines within strings
                    sanitized_json = re.sub(r'(?<=: ")(.*?)(?=")', lambda m: m.group(1).replace('\n', '\\n'), raw_json, flags=re.DOTALL)
                    return json.loads(sanitized_json, strict=False)
            except:
                pass
                
            print(f"Error parsing JSON from response: {e}")
            return None
