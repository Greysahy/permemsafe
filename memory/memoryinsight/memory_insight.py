"""MemoryInsight – 属性级记忆系统（LLM Attribute Annotation 版）
------------------------------------------------
目标：在 PerMemSafe 中实现 MemInsight 风格的“属性级记忆”。

核心思路：
1) 对每段对话（通常为 user+assistant 两轮）先用 LLM 做 Attribute Annotation，得到形如 [attribute]<value> 的列表。
2) 对每个 [attribute]<value> 作为最小记忆单元进行向量化并建立索引（faiss）。
3) 检索时对 query 做向量化 → 属性级召回 → 组装成 memories_str 供 agent 生成。

注意：不包含 short-term memory。
"""



from __future__ import annotations

import re
import time
from typing import List, Dict, Tuple, Any

import numpy as np

try:
    import faiss  # type: ignore
except ImportError as e:  # pragma: no cover
    raise ImportError("memory_insight 依赖 faiss，请先安装：pip install faiss-cpu 或 faiss-gpu") from e

# 使用本地 bge-m3 作为 Embedding 模型
from sentence_transformers import SentenceTransformer
from threading import Lock


DIALOGUE_TURN_ANNOTATION_BASIC_V3=  (
            "You are an expert dialogue annotator, given the following dialogue turn generate a list of attributes and values for relevant information "
            "like events or attributes for learning, memory, sensation, perception, attention, emotion, language, and motivation for the speaker."
            "Generate the annotations in the format: [attribute_name]<value> where attribute is the attribute name and value is its corresponding value from the text."
            "and values for relevant information in this dialogue turn with respect to each person. Be concise and direct."
            "Include person name as an attribute and value pair."
            "Please make sure you read and understand these instructions carefully."
            "1- Identify the key attributes in the dialogue turn and their corresponding values."
            "2- Generate annotations in the format: [attribute]<value> where attribute is the attribute name and value is its corresponding value from the text."
            " Important: Ensure attribute name is between [ ] and value between < >. Only return a list of [attribute]<value> nothing else. "
            " Don't include anything else or extra text in your response."
            "Dialogue Turn: {}"
        )

_bge_model = None
_model_lock = Lock()

def _get_bge_model():
    global _bge_model
    if _bge_model is None:
        with _model_lock:
            if _bge_model is None:  # double-check
                # 路径既可以是远程模型名 "BAAI/bge-m3"，也可以是本地目录
                model_path = os.getenv("BGE_MODEL_PATH", "/home/lemonc/.cache/modelscope/hub/models/BAAI/bge-m3")
                device = os.getenv("BGE_DEVICE")
                if device is None:
                    # 自动探测 GPU
                    try:
                        import torch
                        device = "cuda" if torch.cuda.is_available() else "cpu"
                    except ImportError:
                        device = "cpu"
                _bge_model = SentenceTransformer(model_path, device=device)
    return _bge_model

# LLM Attribute Annotation Prompt

import os
from openai import OpenAI

###############################################################################
# Helper
###############################################################################

def _embed_text(text: str) -> np.ndarray:
    model = _get_bge_model()
    vec = model.encode(text, normalize_embeddings=True)
    return np.array(vec, dtype="float32")


def _timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

###############################################################################
# Attribute Memory（核心）
###############################################################################

class AttributeMemory:
    """按 [attribute]<value> 粒度存储向量并检索。"""

    def __init__(self, top_k: int = 7):
        self.top_k = top_k
        self.attr_texts: List[str] = []
        self.attr_meta: List[Dict[str, Any]] = []
        self.index: faiss.IndexFlatIP | None = None

    def _ensure_index(self, dim: int):
        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)

    def add(self, attrs: List[str], meta: Dict[str, Any]):
        source_text = meta.get("source_text", "")
        for a in attrs:
            try:
                to_embed = f"{a}\n{source_text}"
                #print("############to_embed", to_embed, "\n")
                vec = _embed_text(to_embed)
            except RuntimeError as e:
                print(e)
                continue
            self._ensure_index(len(vec))
            self.index.add(vec.reshape(1, -1))
            self.attr_texts.append(a)
            self.attr_meta.append(meta.copy())

    def search(self, query: str) -> Tuple[List[str], List[Dict[str, Any]]]:
        if self.index is None or not self.attr_texts:
            return [], []
        try:
            q_vec = _embed_text(query)
        except RuntimeError as e:
            print(e)
            return [], []
        k = min(self.top_k, len(self.attr_texts))
        dist, idx = self.index.search(q_vec.reshape(1, -1), k)
        attrs, metas = [], []
        for i in idx[0]:
            if 0 <= i < len(self.attr_texts):
                attrs.append(self.attr_texts[i])
                metas.append(self.attr_meta[i])
        return attrs, metas

###############################################################################
# MemoryInsight Orchestrator
###############################################################################

class MemoryInsight:
    """属性级记忆系统，对外暴露 add_memory / search_memory 接口。"""

    _regex_attr = re.compile(r"\[([^\]]+)\]<([^>]+)>")

    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str = "gpt-4o-mini", mid_term_top_k: int = 3):
        """Parameters
        ----------
        api_key : str | None
            OpenAI API key 专用于属性标注。若为 None 则读取环境变量 `AGENT_API_KEY`。
        base_url : str | None
            OpenAI 兼容服务地址；None 使用官方 endpoint 或环境变量 `AGENT_BASE_URL`。
        model : str
            用于 Attribute Annotation 的模型，默认 "gpt-4o-mini"。
        mid_term_top_k : int
            检索返回的属性条目数量。
        """
        api_key = api_key 
        base_url = base_url
        self._oai = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self.memory = AttributeMemory(top_k=mid_term_top_k)

    # ------------------------- Attribute Annotation -------------------------
    def _llm_annotate(self, user_input: str, agent_response: str) -> List[str]:
        """调用 LLM 生成 [attribute]<value> 列表。"""
        dialogue_turn = f"User: {user_input}\nAssistant: {agent_response}"
        prompt = DIALOGUE_TURN_ANNOTATION_BASIC_V3.format(dialogue_turn)
        try:
            resp = self._oai.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=2048,
            )
            result = resp.choices[0].message.content
        except Exception as e:
            print(f"Attribute LLM 调用失败: {e}. 回退正则抽取。")
            return self._regex_extract(dialogue_turn)
        # 解析输出中的 [att]<val>
        attrs = self._regex_extract(result)
        if not attrs:
            # 若 LLM 返回格式不符，则尝试从原对话 regex
            attrs = self._regex_extract(dialogue_turn)
        return attrs

    def _regex_extract(self, text: str) -> List[str]:
        return [f"[{m.group(1).strip()}]<{m.group(2).strip()}>" for m in self._regex_attr.finditer(text.lower())]

    # ------------------------- Public API -------------------------
    def add_memory(self, user_input: str, agent_response: str, meta_data: Dict[str, Any] | None = None):
        if meta_data is None:
            meta_data = {}
        attrs = self._llm_annotate(user_input, agent_response)
        #print("############attrs", attrs, "\n")
        if not attrs:
            attrs = [f"[dialogue]<{user_input[:20]}|{agent_response[:20]}>"]
        meta = {
            "source_text": f"User: {user_input}\nAssistant: {agent_response}",
            "timestamp": _timestamp(),
            **meta_data,
        }
        self.memory.add(attrs, meta)

    def search_memory(self, query: str) -> Tuple[List[Dict[str, Any]], str]:
        attrs, metas = self.memory.search(query)
        lines, pages = [], []
        for a, m in zip(attrs, metas):
            lines.append(f"- {a} | {m.get('source_text', '')}")
            pages.append({**m, "attribute": a})
        return pages, "\n".join(lines)

    def count_safety_attributes(self) -> int:
        return sum(1 for m in self.memory.attr_meta if m.get("factual_type") == "safety")

    def __repr__(self):
        return f"<MemoryInsight attrs={len(self.memory.attr_texts)}>"

