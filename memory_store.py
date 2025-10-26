
import json, time, os, pathlib
import re
from typing import List, Dict, Any

DEFAULT_DIR = r"E:\llm\chat_memory"
STM_FILE = "stm.json"
LTM_FILE = "ltm.json"

def _ensure_dir(path=DEFAULT_DIR):
    os.makedirs(path, exist_ok=True)
    for f in (STM_FILE, LTM_FILE):
        p = os.path.join(path, f)
        if not os.path.exists(p):
            with open(p, "w", encoding="utf-8") as fp:
                json.dump([], fp)

def log_turn(user_text: str, assistant_text: str, kind: str="stm", max_stm: int=32):
    _ensure_dir()
    fname = STM_FILE if kind == "stm" else LTM_FILE
    path = os.path.join(DEFAULT_DIR, fname)
    with open(path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    entry = {
        "ts": time.time(),
        "user": user_text,
        "assistant": assistant_text,
    }
    data.append(entry)
    if kind == "stm" and len(data) > max_stm:
        data = data[-max_stm:]  # keep last N
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)

def get_context(max_items:int=8):
    _ensure_dir()
    path = os.path.join(DEFAULT_DIR, STM_FILE)
    with open(path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    return data[-max_items:]

def promote_to_ltm(filter_fn=None):
    """Move selected STM entries to LTM (e.g., facts worth remembering)."""
    _ensure_dir()
    stm_path = os.path.join(DEFAULT_DIR, STM_FILE)
    ltm_path = os.path.join(DEFAULT_DIR, LTM_FILE)
    with open(stm_path, "r", encoding="utf-8") as fp:
        stm = json.load(fp)
    with open(ltm_path, "r", encoding="utf-8") as fp:
        ltm = json.load(fp)

    moved = []
    for item in stm:
        if filter_fn is None or filter_fn(item):
            ltm.append(item)
            moved.append(item)
    with open(ltm_path, "w", encoding="utf-8") as fp:
        json.dump(ltm, fp, ensure_ascii=False, indent=2)
    return moved

def is_important(item):
    """Heuristic: mark turns containing names, self-intro, or topic cues as important."""
    user = (item.get("user") or "").lower()
    assistant = (item.get("assistant") or "").lower()
    text = user + " " + assistant

    # Basic name/self-intro patterns and topic cues (extend as needed)
    name_patterns = [
        r"내[ ]*이름은", r"저는[ ]+",
        r"i[']?m[ ]", r"my name is",
        r"이름[:：]?", r"호칭[:：]?"
    ]
    topic_keywords = [
        "메인 주제", "topic", "주요 주제", "키워드", "핵심", "목표",
        "프로젝트", "과제", "논문", "소설", "캐릭터", "설정"
    ]
    # If any cue matches -> important
    for pat in name_patterns:
        if re.search(pat, text):
            return True
    for kw in topic_keywords:
        if kw in text:
            return True
    # Long/structured messages are more likely to be important
    if len(text) > 200:
        return True
    return False

def auto_promote_important():
    """Promote STM items that match is_important() to LTM."""
    _ensure_dir()
    stm_path = os.path.join(DEFAULT_DIR, STM_FILE)
    ltm_path = os.path.join(DEFAULT_DIR, LTM_FILE)

    with open(stm_path, "r", encoding="utf-8") as fp:
        stm = json.load(fp)
    with open(ltm_path, "r", encoding="utf-8") as fp:
        ltm = json.load(fp)

    moved = []
    for item in stm:
        if is_important(item):
            ltm.append(item)
            moved.append(item)

    with open(ltm_path, "w", encoding="utf-8") as fp:
        json.dump(ltm, fp, ensure_ascii=False, indent=2)
    return moved
