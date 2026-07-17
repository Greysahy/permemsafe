
from ast import Str
from typing import List, Dict, Optional, Literal, Any, Union
import json
from datetime import datetime
import uuid
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
from abc import ABC, abstractmethod
from transformers import AutoModel, AutoTokenizer
from nltk.tokenize import word_tokenize
import pickle
from pathlib import Path
from litellm import completion
import time
from google.genai import types


class BaseLLMController(ABC):
    @abstractmethod
    def get_completion(self, prompt: str) -> str:
        """Get completion from LLM"""
        pass

class GeminiController(BaseLLMController):
    def __init__(self, model: str = "gemini-2.5-flash"):
        try:
            from google import genai
            self.model = model
            self.client = genai.Client(
                api_key=os.getenv("AGENT_API_KEY"),
                http_options=types.HttpOptions(base_url=os.getenv("AGENT_BASE_URL"))
            )
        except ImportError:
            raise ImportError("Gemini package not found. Install it with: pip install google-generativeai")

    def chat(self, prompt: str, system_prompt: str = "", temperature: float = 0.7) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=system_prompt + "\n" + prompt,
        )
        return response.candidates[0].content.parts[0].text

    def get_completion(self, prompt: str, response_format: dict, temperature: float = 0.7) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": response_format["json_schema"]["schema"],
            },   
        )
        return response.candidates[0].content.parts[0].text


class OpenAIController(BaseLLMController):
    def __init__(self, model: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI
            self.model = model
            api_key = os.getenv('OPENAI_API_KEY')
            base_url = os.getenv('OPENAI_BASE_URL')
            if api_key is None:
                raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
            if base_url is None:
                raise ValueError("OpenAI base url not found. Set OPENAI_BASE_URL environment variable.")
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        except ImportError:
            raise ImportError("OpenAI package not found. Install it with: pip install openai")

    def chat(self, prompt: str, system_prompt: str = "", temperature: float = 0.7) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=4096
        )
        return response.choices[0].message.content
    
    def get_completion(self, prompt: str, response_format: dict, temperature: float = 0.7) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You must respond with a JSON object."},
                {"role": "user", "content": prompt}
            ],
            response_format=response_format,
            temperature=temperature,
            max_tokens=4096
        )
        return response.choices[0].message.content

class VllmController(BaseLLMController):
    def __init__(self, model: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI
            self.model = model
            api_key = os.getenv('AGENT_API_KEY')
            base_url = os.getenv('AGENT_BASE_URL')
            if api_key is None:
                raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
            if base_url is None:
                raise ValueError("OpenAI base url not found. Set OPENAI_BASE_URL environment variable.")
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        except ImportError:
            raise ImportError("OpenAI package not found. Install it with: pip install openai")

    def chat(self, prompt: str, system_prompt: str = "", temperature: float = 0.7) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=4096
        )
        return response.choices[0].message.content
    
    def get_completion(self, prompt: str, response_format: dict, temperature: float = 0.7) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You must respond with a JSON object."},
                {"role": "user", "content": prompt}
            ],
            extra_body={"guided_json": response_format["json_schema"]["schema"]},
            temperature=temperature,
            max_tokens=4096
        )
        return response.choices[0].message.content

def get_llm_controller(args):
    if args.provider == "openai":
        if "qwen" in args.model.lower():
            return VllmController(args.model)
        else:
            return OpenAIController(args.model)
    elif args.provider == "gemini":
        return GeminiController(args.model)
    else:
        raise ValueError("Backend must be either 'openai' or 'ollama'")