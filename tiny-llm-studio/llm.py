# llm.py
# Everything about YOUR model: dataset parsing, tokenizer, TinyGPT, training, generation.
# No pretrained weights, no external LLM. Trained from scratch on the dataset you upload.

import csv
import io
import json
import math
import random
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_blocks import Block

# ----------------------------------------------------------------------------
# Tokenizer
# ----------------------------------------------------------------------------
SPECIALS = ["<pad>", "<unk>", "<user>", "<bot>", "<end>", "<call>"]
PAD, UNK, USER, BOT, END, CALL = range(6)
NUM = "<num>"  # every number in a user message becomes this token, so "add 5 and 7" == "add 12 and 90"

TOKEN_RE = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
CALL_RE = re.compile(r"^\s*CALL\s*:\s*(\S+)\s*$", re.IGNORECASE)


def tokenize(text):
    return TOKEN_RE.findall(text)


def tokenize_user(text):
    out = []
    for t in tokenize(text):
        t = t.lower()
        out.append(NUM if t.isdigit() else t)
    return out


class Tokenizer:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, pairs):
        words = set()
        for user, bot in pairs:
            words.update(tokenize_user(user))
            m = CALL_RE.match(bot)
            words.update(tokenize(m.group(1)) if m else tokenize(bot))
        return cls(SPECIALS + sorted(words))

    def _ids(self, toks):
        return [self.stoi.get(t, UNK) for t in toks]

    def encode_user(self, text):
        return self._ids(tokenize_user(text))

    def encode_bot(self, text):
        return self._ids(tokenize(text))

    def decode(self, ids):
        toks = [self.itos[i] for i in ids if i >= len(SPECIALS)]
        text = " ".join(toks)
        text = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", text)
        text = re.sub(r"([(\[{$])\s+", r"\1", text)
        return text.strip()


# ----------------------------------------------------------------------------
# Dataset parsing
# ----------------------------------------------------------------------------
USER_KEYS = ("user", "prompt", "question", "input", "instruction", "human")
BOT_KEYS = ("assistant", "bot", "response", "answer", "output", "reply", "ai")


def _row_to_pair(row):
    if not isinstance(row, dict):
        raise ValueError("each JSON row must be an object like {\"user\": \"...\", \"assistant\": \"...\"}")
    low = {str(k).lower(): v for k, v in row.items()}
    user = next((low[k] for k in USER_KEYS if k in low), None)
    if user is None:
        raise ValueError(f"row has no user field (use one of {USER_KEYS}): {row}")
    if "tool" in low and low["tool"]:
        bot = f"CALL: {low['tool']}"
    else:
        bot = next((low[k] for k in BOT_KEYS if k in low), None)
        if bot is None:
            raise ValueError(f"row has no assistant field (use one of {BOT_KEYS} or 'tool'): {row}")
    return str(user).strip(), str(bot).strip()


def parse_dataset(filename, raw):
    """Return a list of (user_text, bot_text). Supports .json, .jsonl, .csv, .txt"""
    text = raw.decode("utf-8-sig", errors="ignore")
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "txt"
    pairs = []

    if ext in ("json", "jsonl"):
        s = text.strip()
        rows = json.loads(s) if s.startswith("[") else [json.loads(l) for l in s.splitlines() if l.strip()]
        pairs = [_row_to_pair(r) for r in rows]

    elif ext == "csv":
        for i, row in enumerate(csv.reader(io.StringIO(text))):
            if len(row) < 2:
                continue
            if i == 0 and row[0].strip().lower() in USER_KEYS:
                continue  # header
            pairs.append((row[0].strip(), row[1].strip()))

    else:  # txt
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if any(re.match(r"(?i)^(user|human|q)\s*:", l) for l in lines):
            cur = None
            for l in lines:
                m = re.match(r"(?i)^(user|human|q)\s*:\s*(.*)", l)
                if m:
                    cur = m.group(2)
                    continue
                m = re.match(r"(?i)^(assistant|bot|ai|a)\s*:\s*(.*)", l)
                if m and cur is not None:
                    pairs.append((cur, m.group(2)))
                    cur = None
        else:  # alternating lines: user, bot, user, bot ...
            for i in range(0, len(lines) - 1, 2):
                pairs.append((lines[i], lines[i + 1]))

    pairs = [(u, b) for u, b in pairs if u and b]
    if len(pairs) < 3:
        raise ValueError("Found fewer than 3 usable user/assistant pairs. Check the dataset format.")
    return pairs


def encode_pair(tok, user, bot, max_len):
    u = tok.encode_user(user)
    m = CALL_RE.match(bot)
    b = [CALL] + tok.encode_bot(m.group(1)) if m else tok.encode_bot(bot)
    seq = [USER] + u + [BOT] + b + [END]
    labels = [-100] * (len(u) + 2) + b + [END]  # only learn to predict the assistant part
    return seq[:max_len], labels[:max_len]


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class TinyGPT(nn.Module):
    def __init__(self, vocab_size, block_size, embedding_dim, n_heads, n_layers, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding(idx) + self.position_embedding(torch.arange(T, device=idx.device))
        x = self.ln_f(self.blocks(x))
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, ids, temperature=0.4, top_k=15, max_new_tokens=80):
        self.eval()
        dev = next(self.parameters()).device
        idx = torch.tensor([ids], dtype=torch.long, device=dev)
        out = []
        for _ in range(max_new_tokens):
            if idx.size(1) > self.block_size:
                break
            logits, _ = self(idx)
            logits = logits[:, -1, :].clone()
            logits[:, [PAD, UNK, USER, BOT]] = float("-inf")
            if temperature <= 0.05:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            t = int(nxt.item())
            if t == END:
                break
            out.append(t)
            idx = torch.cat([idx, nxt], dim=1)
        return out


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
DEFAULTS = dict(steps=3000, embedding_dim=64, n_heads=4, n_layers=3, lr=1e-3, batch_size=32, dropout=0.1, max_block=128)


def train_model(pairs, cfg, on_progress=None):
    cfg = {**DEFAULTS, **cfg}
    if cfg["embedding_dim"] % cfg["n_heads"] != 0:
        raise ValueError("embedding_dim must be divisible by n_heads")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = Tokenizer.build(pairs)
    data = [encode_pair(tok, u, b, cfg["max_block"] + 1) for u, b in pairs]
    block_size = max(8, max(len(s) for s, _ in data) - 1)

    model = TinyGPT(len(tok.itos), block_size, cfg["embedding_dim"], cfg["n_heads"], cfg["n_layers"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    total, warm = cfg["steps"], max(1, min(100, cfg["steps"] // 10))

    def lr_at(step):
        if step < warm:
            return cfg["lr"] * (step + 1) / warm
        p = (step - warm) / max(1, total - warm)
        return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    loss_val = float("nan")
    model.train()
    for step in range(total):
        batch = random.choices(data, k=cfg["batch_size"])
        L = max(len(s) for s, _ in batch) - 1
        x = torch.full((len(batch), L), PAD, dtype=torch.long)
        y = torch.full((len(batch), L), -100, dtype=torch.long)
        for i, (s, lab) in enumerate(batch):
            n = len(s) - 1
            x[i, :n] = torch.tensor(s[:-1])
            y[i, :n] = torch.tensor(lab[1:])
        x, y = x.to(device), y.to(device)

        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        loss_val = loss.item()
        if on_progress and (step % 10 == 0 or step == total - 1):
            on_progress(step + 1, total, loss_val)

    model.eval()
    model.to("cpu")
    info = dict(
        cfg,
        block_size=block_size,
        vocab_size=len(tok.itos),
        examples=len(pairs),
        n_params=sum(p.numel() for p in model.parameters()),
        final_loss=round(loss_val, 4),
    )
    return model, tok, info


# ----------------------------------------------------------------------------
# Inference helpers
# ----------------------------------------------------------------------------
def build_prompt(tok, text, block_size):
    u = tok.encode_user(text)[: max(1, block_size // 2)]
    return [USER] + u + [BOT]


def interpret(tok, out_ids):
    """Turn generated ids into ('call', tool_name) or ('text', reply)."""
    if out_ids and out_ids[0] == CALL:
        return "call", "".join(tok.itos[i] for i in out_ids[1:] if i >= len(SPECIALS))
    return "text", tok.decode(out_ids)


# ----------------------------------------------------------------------------
# Save / load
# ----------------------------------------------------------------------------
def save_checkpoint(path, model, tok, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "vocab": tok.itos, "info": info}, path)


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu")
    info = ck["info"]
    model = TinyGPT(info["vocab_size"], info["block_size"], info["embedding_dim"], info["n_heads"], info["n_layers"], info["dropout"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, Tokenizer(ck["vocab"]), info
