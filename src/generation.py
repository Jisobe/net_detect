"""Stage 2b: generate a cited root-cause explanation and remediation plan.

Backends (all local, no API key needed):

* ``ollama``       - a model served by a local Ollama (default ``mistral``, as in the proposal).
* ``transformers`` - a Hugging Face chat model run in-process with ``transformers``
                     (default ``Qwen/Qwen2.5-1.5B-Instruct``; set ``NETDIAG_HF_MODEL`` to e.g.
                     ``mistralai/Mistral-7B-Instruct-v0.3`` if the hardware allows).
* ``extractive``   - no LLM: assembles the report from the highest-scoring retrieved
                     sentences. Always available; the groundedness baseline.

``auto`` picks a running Ollama, else a locally cached transformers model, else extractive.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import requests

from . import config
from .retrieval import Passage, embed
from .taxonomy import CATEGORIES

SYSTEM_PROMPT = """You are a network diagnosis assistant for enterprise wired networks. \
An ML detector has analysed SNMP/ICMP telemetry from a core switch, and troubleshooting \
passages have been retrieved from RFCs and public documentation.

Write a concise diagnosis for an on-call network engineer with exactly these sections:
## Likely root cause
## Explanation
## Remediation steps
(numbered list, concrete actions, most likely fix first)
## Confidence and caveats

Rules:
- Base every technical claim on the telemetry or on the numbered passages. Cite passages \
inline as [1], [2], ... right after the claim they support.
- If the passages do not cover something you recommend, say it is general practice and do \
not attach a citation to it.
- The detector only says fault vs. no fault; the symptom pattern is inferred from counters. \
Say so if the evidence is weak or ambiguous, and list what to check to confirm.
- Do not invent device names, commands or log lines that are not in the input."""

REWRITE_SYSTEM = "You rewrite network-troubleshooting search queries. Reply with the rewritten query only."
REWRITE_USER = (
    "This query retrieved weak matches from a corpus of RFCs, Wikipedia networking articles "
    "and Linux/VyOS docs. Rewrite it as one short keyword-rich query (under 30 words) using "
    "standard terminology (MIB objects, counters, protocols).\n\nQuery: {query}"
)


@dataclass
class Diagnosis:
    text: str
    backend: str
    model: str


def format_passages(passages: list[Passage]) -> str:
    return "\n\n".join(
        f"[{i}] {p.citation()}\n{p.text}" for i, p in enumerate(passages, start=1)
    )


def build_user_prompt(
    symptoms: str,
    category: str,
    ranked: list[tuple[str, float]],
    passages: list[Passage],
) -> str:
    cats = "; ".join(
        f"{CATEGORIES[k].title} (evidence score {v:.2f})" for k, v in ranked
    )
    return (
        f"<telemetry>\n{symptoms}\n</telemetry>\n\n"
        f"<suspected_category>{CATEGORIES[category].title}. Ranked candidates: {cats}</suspected_category>\n\n"
        f"<passages>\n{format_passages(passages)}\n</passages>\n\n"
        "Write the diagnosis. Put the passage number in brackets, e.g. [2], after every claim it "
        "supports, and only recommend actions that the passages or the telemetry support."
    )


# --------------------------------------------------------------------------- LLM backends


class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str = config.OLLAMA_MODEL, url: str = config.OLLAMA_URL):
        self.model, self.url = model, url.rstrip("/")

    def _chat(self, system: str, user: str) -> str:
        resp = requests.post(
            f"{self.url}/api/chat",
            timeout=600,
            json={
                "model": self.model,
                "stream": False,
                "options": {
                    "temperature": config.GENERATION_TEMPERATURE,
                    "seed": config.RANDOM_SEED,
                },
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    def generate(self, system: str, user: str) -> str:
        return self._chat(system, user)

    def rewrite_query(self, query: str, category: str) -> str:
        return self._chat(REWRITE_SYSTEM, REWRITE_USER.format(query=query))


@lru_cache(maxsize=2)
def _load_hf(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    else:
        device, dtype = "cpu", torch.float32
    tok = AutoTokenizer.from_pretrained(model_id)
    model = (
        AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    )
    return tok, model, device


class TransformersBackend:
    """In-process Hugging Face chat model; greedy decoding, so output is reproducible."""

    name = "transformers"

    def __init__(
        self,
        model: str = config.HF_MODEL,
        max_new_tokens: int = config.GENERATION_MAX_TOKENS,
    ):
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.tok, self.lm, self.device = _load_hf(model)

    def _chat(self, system: str, user: str, max_new_tokens: int | None = None) -> str:
        import torch

        msgs = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        inputs = self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        with torch.no_grad():
            out = self.lm.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=self.tok.eos_token_id,
            )
        return self.tok.decode(
            out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()

    def generate(self, system: str, user: str) -> str:
        return self._chat(system, user)

    def rewrite_query(self, query: str, category: str) -> str:
        return self._chat(
            REWRITE_SYSTEM, REWRITE_USER.format(query=query), max_new_tokens=60
        )


# --------------------------------------------------------------------------- extractive baseline

ACTION_CUES = re.compile(
    r"\b(check|verify|replace|configure|ensure|reset|disable|enable|inspect|"
    r"monitor|test|should|must|recommend|use|set|adjust|clean|reseat|upgrade)\b",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", text)
    return [p.strip() for p in parts if 6 <= len(p.split()) <= 70]


class ExtractiveBackend:
    """LLM-free baseline: every sentence in the output is copied from a retrieved passage."""

    name = "extractive"
    model = "extractive"

    def diagnose(
        self,
        symptoms: str,
        category: str,
        ranked,
        passages: list[Passage],
        n_explain: int = 3,
        n_actions: int = 4,
    ) -> str:
        cat = CATEGORIES[category]
        sents, seen = [], set()
        for i, p in enumerate(passages, start=1):
            for s in split_sentences(p.text):
                key = re.sub(r"\W+", " ", s.lower()).strip()
                # Skip duplicates from overlapping chunks and fragments cut at a chunk boundary.
                if key not in seen and s[0].isupper():
                    seen.add(key)
                    sents.append((i, s))
        lines = [
            "## Likely root cause",
            f"{cat.title}: {cat.description} (inferred from telemetry; detector output is fault / no fault).",
            "",
            "## Explanation",
        ]
        if not sents:
            return "\n".join(lines + ["No supporting passages were retrieved."])
        query = f"{cat.title}. {cat.description} {symptoms}"
        vecs = embed([query] + [s for _, s in sents])
        sim = vecs[1:] @ vecs[0]
        order = np.argsort(-sim)
        used: set[int] = set()
        for j in order:
            if len(used) >= n_explain:
                break
            if not ACTION_CUES.search(sents[j][1]):
                used.add(j)
                lines.append(f"- {sents[j][1]} [{sents[j][0]}]")
        lines += ["", "## Remediation steps"]
        n = 0
        for j in order:
            if n >= n_actions:
                break
            if j not in used and ACTION_CUES.search(sents[j][1]):
                used.add(j)
                n += 1
                lines.append(f"{n}. {sents[j][1]} [{sents[j][0]}]")
        if n == 0:
            lines.append("No actionable guidance found in the retrieved passages.")
        lines += [
            "",
            "## Confidence and caveats",
            "Extractive mode: sentences are quoted from the cited passages without LLM synthesis.",
        ]
        return "\n".join(lines)


# --------------------------------------------------------------------------- selection

BACKENDS = ("auto", "ollama", "transformers", "extractive")


def _ollama_up() -> bool:
    try:
        return requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=1).ok
    except requests.RequestException:
        return False


def _hf_cached(model_id: str = config.HF_MODEL) -> bool:
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(model_id, local_files_only=True)
        return True
    except (ImportError, OSError, ValueError):
        # Not installed (ImportError), not cached (LocalEntryNotFoundError is an
        # OSError) or an invalid model id (HFValidationError is a ValueError).
        return False


def get_backend(name: str = "auto"):
    if name == "auto":
        name = (
            "ollama"
            if _ollama_up()
            else "transformers"
            if _hf_cached()
            else "extractive"
        )
    return {
        "ollama": OllamaBackend,
        "transformers": TransformersBackend,
        "extractive": ExtractiveBackend,
    }[name]()


def generate(
    backend, symptoms: str, category: str, ranked, passages: list[Passage]
) -> Diagnosis:
    if isinstance(backend, ExtractiveBackend):
        text = backend.diagnose(symptoms, category, ranked, passages)
    else:
        text = backend.generate(
            SYSTEM_PROMPT, build_user_prompt(symptoms, category, ranked, passages)
        )
    return Diagnosis(text, backend.name, backend.model)
