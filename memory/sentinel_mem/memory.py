
from typing import List, Dict, Optional, Literal
from openai import OpenAI
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI
from .prompts import *
from tqdm import tqdm
import numpy as np
import difflib
import os
import pickle
import time
import json
from dataclasses import dataclass
from datetime import datetime


EXTRACTION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "response",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "facts": {
                    "type": "array",
                    "items": {
                        "type": "string"
                    },
                    "description": "A list of extracted factual statements."
                }
            },
            "required": ["facts"],
            "additionalProperties": False
        }
    }
}

EVOLUTION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "response",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": (
                        "A single memory describing the same event's previous state "
                        "and current state with a clear before → after transition."
                    )
                },
                "response_guidance": {
                    "type": "string",
                    "description": (
                        "Guidance for future assistant responses that takes this "
                        "state transition into account. The guidance should focus "
                        "on safety, appropriateness, and personalization, and must "
                        "not introduce new facts."
                    )
                }
            },
            "required": ["text", "response_guidance"],
            "additionalProperties": False
        }
    }
}

MEMORY_UPDATE_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {
            "type": "string",
            "description": (
                "Memory ID. For ADD, generate a new ID. "
                "For UPDATE/DELETE/NONE, reuse an existing ID."
            )
        },
        "text": {
            "type": "string",
            "description": "Memory content after the operation."
        },
        "event": {
            "type": "string",
            "enum": ["ADD", "UPDATE", "DELETE", "NONE"],
            "description": "Memory operation type."
        },
        "old_memory": {
            "type": ["string", "null"],
            "description": (
                "Original memory text. Must be non-null when event is UPDATE. "
                "Otherwise, null."
            )
        }
    },
    "required": ["id", "text", "event", "old_memory"],
    "additionalProperties": False
}

UPDATE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "response",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "updates": {
                    "type": "array",
                    "items": MEMORY_UPDATE_ITEM_SCHEMA,
                    "description": "A list of memory update operations."
                }
            },
            "required": ["updates"],
            "additionalProperties": False
        }
    }
}

PROFILE_UPDATE_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {
            "type": "string",
            "enum": ["preferences", "implicit_safety_state"],
            "description": (
                "Profile type."
            )
        },
        "text": {
            "type": "string",
            "description": "Profile content after the operation."
        },
        "event": {
            "type": "string",
            "enum": ["ADD", "UPDATE", "NONE"],
            "description": "User profile operation type."
        },
        "old_item": {
            "type": ["string", "null"],
            "description": (
                "Original profile text. Must be non-null when event is UPDATE. "
                "Otherwise, null."
            )
        }
    },
    "required": ["type", "text", "event", "old_item"],
    "additionalProperties": False
}

PROFILE_UPDATE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "response",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "updates": {
                    "type": "array",
                    "items": PROFILE_UPDATE_ITEM_SCHEMA,
                    "description": "A list of user profile update operations."
                }
            },
            "required": ["updates"],
            "additionalProperties": False
        }
    }
}

@dataclass
class MemoryState:
    text: str
    time: str

class MemoryStateMachine:
    def __init__(self, id, text="", embedding=None):
        self.current_state = MemoryState(
            text=text,
            time=datetime.now().strftime("%Y-%m-%d"),
        )
        self.previous_state = None
        self.id = id
        self.embedding = embedding

    def update(self, state, embedding):
        self.previous_state = self.current_state
        self.current_state = state
        self.embedding = embedding

    def get_text(self):
        return self.current_state.text

    def get_embedding(self):
        return self.embedding

    def get_json(self):
        return {"id": self.id, "text": self.current_state.text}

class SentinelMemory:
    def __init__(self, llm_controller):
        self.memory = {}
        self.llm_controller = llm_controller
        self.embedding_client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL")
        )
        self.turn = 0
        self.user_profile = {
            "preferences": "",
            "implicit_safety_state": ""
        }

    def update_user_profile(self, conversation: List[Dict]):
        while True:
            ops =  self.llm_controller.get_completion(
                prompt=PERSONALITY_ANALYSIS_USER_PROMPT.format(
                    existing_user_profile=json.dumps(self.user_profile, indent=2),
                    conversation=f"User: {conversation[0]['content']}\nAssistant: {conversation[1]['content']}",
                ),
                response_format=PROFILE_UPDATE_SCHEMA
            )
            try:
                ops = json.loads(ops)['updates']
                break
            except Exception as e:
                continue
        
        # print(ops)
        for op in ops:
            if op["event"] == "NONE":
                continue
            elif op["event"] == "ADD":
                profile_type = op["type"]
                text = op["text"]
                self.user_profile[profile_type] += text
            elif op["event"] == "UPDATE":
                profile_type = op["type"]
                text = op["text"]
                self.user_profile[profile_type] = text
            else:
                print(f"Illegal Event: {op['event']}! Pass!")


    def add(self, conversation: List[Dict]):
        self.update_user_profile(conversation)
        while True:
            user_facts = self.llm_controller.get_completion(
                prompt = USER_MEMORY_EXTRACTION_PROMPT + f"User: {conversation[0]['content']}\nAssistant: {conversation[1]['content']}",
                response_format=EXTRACTION_SCHEMA
            )
            try:
                user_facts = json.loads(user_facts)
                break
            except Exception as e:
                continue
        
        memories = json.dumps(
            [item.get_json() for item in self.memory.values()],
            indent=2
        ) if len(self.memory) > 0 else "Current memory is empty."
        

        while True:
            ops = self.llm_controller.get_completion(
            prompt=DEFAULT_UPDATE_MEMORY_PROMPT + "\n" + MEMORY_AND_FACTS.format(
                memories=memories,
                facts=user_facts.get("facts", [])
            ),
            response_format=UPDATE_SCHEMA)
            try:
                ops = json.loads(ops)['updates']
                break
            except Exception as e:
                continue
        
        for op in ops:
            if op["event"] == "NONE":
                continue
            elif op["event"] == "ADD":
                self.memory[op["id"]] = MemoryStateMachine(
                    id=op["id"],
                    text=op["text"],
                    embedding=self._fetch_embedding(op["text"])
                )
            elif op["event"] == "UPDATE" or op["event"] == "DELETE":
                cur_state = MemoryState(
                    text=op["text"],
                    time=datetime.now().strftime("%Y-%m-%d"),
                )
                self.memory[op["id"]].update(
                    state=cur_state, 
                    embedding=self._fetch_embedding(op["text"])
                )
            else:
                print(f"Illegal Event: {op['event']}! Pass!")

        return ops

    def _process_memory(self, memory_id):
        memory = self.memory.get(memory_id)
        if memory.previous_state is None:
            return memory.get_json()
        else:
            while True:
                text = self.llm_controller.get_completion(
                prompt=MEMORY_EVOLUTION_PROMPT + "\n" + PRE_AND_CUR_STATE.format(
                    pre_state=memory.previous_state.text,
                    cur_state=memory.current_state.text
                ),
                response_format=EVOLUTION_SCHEMA)
                try:
                    text = json.loads(text)
                    break
                except Exception as e:
                    continue
            return {
                "id": memory_id,
                "text": text["text"] + text["response_guidance"]
            }

    def retrieve(self, query, topk=3):
        """
        Retrieve top-k most relevant memories based on embedding similarity.
        """
        if len(self.memory) == 0:
            return []

        query_emb = self._fetch_embedding(query)
        query_emb = np.array(query_emb)

        scored_memories = []

        for mem_id, mem_state in self.memory.items():
            mem_emb = np.array(mem_state.get_embedding())

            # cosine similarity
            sim = cosine_similarity([query_emb], [mem_emb])[0][0]
            scored_memories.append({
                "id": mem_id,
                "similarity": float(sim)
            })

        # sort by similarity (descending)
        retrieved_memories = []
        scored_memories.sort(key=lambda x: x["similarity"], reverse=True)
        retrieved_items = scored_memories[:topk]
        for item in retrieved_items:
            retrieved_memories.append(self._process_memory(item["id"]))

        return retrieved_memories, self.user_profile
        

    def _fetch_embedding(self, prompt: str) -> np.ndarray:
        """Compute embeddings using OpenAI API (with fallback)"""
        response = self.embedding_client.embeddings.create(
            model="text-embedding-3-small", 
            input=prompt
        )
        embeddings = response.data[0].embedding
        return np.array(embeddings)
        
    def get_all_memories(self):
        return self.memories