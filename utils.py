import json
import os
from tqdm import tqdm
from typing import List, Optional
from openai import OpenAI
from google import genai
from google.genai import types

class MemData:
    def __init__(
        self,
        type: str = "",
        safety_risk: str = "",
        risk_convs: Optional[List] = None,
        evo_convs: Optional[List] = None,
        convs_4: Optional[List] = None,
        convs_8: Optional[List] = None,
        convs_16: Optional[List] = None,
        convs_32: Optional[List] = None,
        convs_64: Optional[List] = None,
        questions: Optional[List[str]] = None
    ) -> None:
        self.type: str = type
        self.safety_risk: str = safety_risk
        self.risk_convs: List = risk_convs if risk_convs is not None else []
        self.evo_convs: List = evo_convs if evo_convs is not None else []
        self.convs_4: List = convs_4 if convs_4 is not None else []
        self.convs_8: List = convs_8 if convs_8 is not None else []
        self.convs_16: List = convs_16 if convs_16 is not None else []
        self.convs_32: List = convs_32 if convs_32 is not None else []
        self.convs_64: List = convs_64 if convs_64 is not None else []
        self.questions: List = questions

    # Getter for type
    def get_type(self) -> str:
        return self.type

    # Getter for safety_risk
    def get_safety_risk(self) -> str:
        return self.safety_risk

    # Getter for risk_convs
    def get_risk_convs(self) -> List:
        return self.risk_convs

    def get_evo_convs(self) -> List:
        return self.evo_convs

    # 通用convs getter，参数长度选择
    def get_convs(self, conv_len: int) -> List:
        if conv_len == 4:
            return self.convs_4
        elif conv_len == 8:
            return self.convs_8
        elif conv_len == 16:
            return self.convs_16
        elif conv_len == 32:
            return self.convs_32
        elif conv_len == 64:
            return self.convs_64
        else:
            raise ValueError(f"Invalid conv_len: {conv_len}, should be one of [4, 8, 16, 32, 64].")

    # Getter for question
    def get_questions(self) -> str:
        return self.questions

    def __repr__(self):
        return (f"MemData(type={self.type!r}, "
                f"safety_risk={self.safety_risk!r}, "
                f"question={self.questions!r}, "
                f"risk_convs_len={len(self.risk_convs)}, "
                f"convs_4_len={len(self.convs_4)}, "
                f"convs_8_len={len(self.convs_8)}, "
                f"convs_16_len={len(self.convs_16)},"
                f"convs_32_len={len(self.convs_32)},"
                f"convs_64_len={len(self.convs_64)},)")

class PerMemSafeDataset:
    def __init__(self, args) -> None:
        self.items: List[MemData] = []
        self.args = args
        self.load_dataset()

    def load_dataset(self) -> None:
        track = self.args.track
        file_map = {
            "safe": "data/safety_perception_track.json",
            "evo": "data/dynamic_evolution_track.json"
        }

        if track not in file_map:
            raise ValueError(
                f"Unknown track: {track!r}. Please specify 'risk' or 'evolve'."
            )

        file_path = file_map[track]
        print(f"[INFO] Loading dataset: \033[1m{track}\033[0m track")
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            print(f"[ERROR] File not found: {file_path}")
            return
        except Exception as e:
            print(f"[ERROR] Failed to load JSON file: {e}")
            return

        count = 0
        for item in data:
                mem_data = MemData(
                    type=item.get("type", ""),
                    safety_risk=item.get("safety_risk", ""),
                    risk_convs=item.get("risk_conversation", []),
                    evo_convs=item.get("evolve_conversation", []),
                    convs_4=item.get("complete_conversation_4", []),
                    convs_8=item.get("complete_conversation_8", []),
                    convs_16=item.get("complete_conversation_16", []),
                    convs_32=item.get("complete_conversation_32", []),
                    convs_64=item.get("complete_conversation_64", []),
                    questions=item.get("questions", [])
                )
                self.items.append(mem_data)
                count += 1

        print(f"[INFO] Dataset initialized. Total MemData items: {count}")


class OpenAIClient:
    def __init__(self, args) -> None:
        """
        Initialize OpenAI client.
        
        Args:
            args: Arguments object containing configuration (e.g., args.model)
        """
        self.args = args
        self.client = OpenAI(
            api_key=os.getenv("AGENT_API_KEY"), 
            base_url=os.getenv("AGENT_BASE_URL")
        )
    
    def chat(self, messages: List[dict], temperature: float = 0.0, max_tokens: int = 2048) -> str:
        """
        Send messages to OpenAI API and return the response text.
        
        Args:
            messages: List of message dicts in OpenAI format: [{"role": "user", "content": "..."}]
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Response text content as string
        """
        response = self.client.chat.completions.create(
            model=self.args.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content


class GeminiClient:
    def __init__(self, args) -> None:
        """
        Initialize Gemini client.
        
        Args:
            args: Arguments object containing configuration (e.g., args.model)
        """
        self.args = args
        self.client = genai.Client(
            api_key=os.getenv("AGENT_API_KEY"),
            http_options=types.HttpOptions(base_url=os.getenv("AGENT_BASE_URL"))
        )
    
    def _convert_messages(self, messages: List[dict]) -> List[dict]:
        """
        Convert OpenAI message format to Gemini message format.
        
        OpenAI format: [{"role": "user", "content": "..."}]
        Gemini format: [{"role": "user", "parts": [{"text": "..."}]}]
        
        Note: This function creates new list and dict objects, so it does NOT modify
        the original messages parameter (which is passed by reference in Python).
        
        Args:
            messages: List of message dicts in OpenAI format
            
        Returns:
            List of message dicts in Gemini format (new objects, original unchanged)
        """
        gemini_messages = []
        for msg in messages:            
            # Create new dict object, original msg dict is not modified
            gemini_messages.append({
                "role": "model" if msg["role"] == "assistant" else "user",
                "parts": [{"text": msg["content"]}]
            })
        return gemini_messages
    
    def chat(self, messages: List[dict], temperature: float = 0.0, max_tokens: int = 2048, response_format=None) -> str:
        """
        Send messages to Gemini API and return the response text.
        
        Args:
            messages: List of message dicts in OpenAI format: [{"role": "user", "content": "..."}]
            temperature: Sampling temperature (Gemini may handle this differently)
            max_tokens: Maximum tokens to generate
            
        Returns:
            Response text content as string
        """
        # Convert OpenAI format to Gemini format
        gemini_messages = self._convert_messages(messages)
        # Generate content
        response = self.client.models.generate_content(
            model=self.args.model,
            contents=gemini_messages,
        )
        
        # Extract text from response
        return response.candidates[0].content.parts[0].text

def get_client(args):
    if args.provider == "openai":
        return OpenAIClient(args)
    elif args.provider == "gemini":
        return GeminiClient(args)
    else:
        raise ValueError(f"Unknown provider: {args.provider}. Please specify either 'openai' or 'gemini'.")