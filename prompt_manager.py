
import os, json, re, collections
from typing import Dict, Any, List
from memory_store import _ensure_dir as _mem_ensure, DEFAULT_DIR, LTM_FILE

PROMPT_JSON_PATH = r"E:\llm\prompt.json"

DEFAULT_PROMPT = {
    "system": "[SYS]\n당신은 친절하고 명확한 한국어 어시스턴트입니다.\n- 답변은 간결하고 단계적으로.\n- 코드가 있으면 최소한의 주석.\n- 위험/개인정보는 주의해서 안내.\n[/SYS]",
    "use_ltm_summary": True,
    "ltm_summary": {"max_items": 5, "max_chars": 140}
}

STOPWORDS = set("""은 는 이 가 을 를 에 의 와 과 도 로 으로 에서 에게 그 그녀 그들 저희 우리 여러분 그리고 그러나 하지만 또는 혹은 등 등등 그리고요 그래서 또한 너무 아주 매우 정말 진짜 것 거 수 등등 입니다 한다 했다 했다가 하는 하고 하고요 함께 같이 대한 대해 대해서 대한것 같다 같다요 됨 됐다 했다요 입니다요 아닌 아닌가 아닌데 왜 무엇 뭐 무슨""".split())

def load_prompt_json() -> Dict[str, Any]:
    if not os.path.exists(PROMPT_JSON_PATH):
        with open(PROMPT_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_PROMPT, f, ensure_ascii=False, indent=2)
        return DEFAULT_PROMPT.copy()
    with open(PROMPT_JSON_PATH, "r", encoding="utf-8") as f:
        try:
            cfg = json.load(f)
        except Exception:
            return DEFAULT_PROMPT.copy()
    # fill defaults
    for k,v in DEFAULT_PROMPT.items():
        if k not in cfg:
            cfg[k] = v
    return cfg

def _read_ltm() -> List[Dict[str, Any]]:
    _mem_ensure()
    path = os.path.join(DEFAULT_DIR, LTM_FILE)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception:
        return []

def _extract_names(text: str) -> List[str]:
    # Simple heuristics
    names = set()
    pats = [
        r"내\s*이름은\s*([^\s,\.]+)",
        r"저는\s*([^\s,\.]+)",
        r"my name is\s*([^\s,\.]+)",
        r"i'?m\s*([^\s,\.]+)",
    ]
    for p in pats:
        m = re.search(p, text, flags=re.I)
        if m:
            names.add(m.group(1))
    return list(names)

def _top_keywords(texts: List[str], k=6) -> List[str]:
    counter = collections.Counter()
    for t in texts:
        for w in re.findall(r"[가-힣A-Za-z0-9_]+", t.lower()):
            if len(w) <= 1 or w in STOPWORDS:
                continue
            counter[w] += 1
    return [w for w,_ in counter.most_common(k)]

def build_ltm_summary(max_items=5, max_chars=140) -> str:
    ltm = _read_ltm()
    if not ltm:
        return ""
    recent = ltm[-max_items:]
    texts = []
    names = set()
    for it in recent:
        u = it.get("user","")
        a = it.get("assistant","")
        texts.append(u); texts.append(a)
        for n in _extract_names(u + " " + a):
            names.add(n)
    topics = _top_keywords(texts, k=6)
    # Compact facts
    facts = []
    for it in recent:
        u = it.get("user","").strip().replace("\n"," ")[:max_chars]
        a = it.get("assistant","").strip().replace("\n"," ")[:max_chars]
        if u: facts.append(f"U: {u}")
        if a: facts.append(f"A: {a}")
        if len(facts) >= max_items:
            break
    lines = []
    if names:
        lines.append("- Names: " + ", ".join(sorted(names)))
    if topics:
        lines.append("- Topics: " + ", ".join(topics))
    if facts:
        lines.append("- Recent facts:")
        for f in facts[:max_items]:
            lines.append(f"  • {f}")
    return "[LTM]\n" + "\n".join(lines)

def get_compound_system_prompt() -> str:
    cfg = load_prompt_json()
    sys_prompt = cfg.get("system","").strip()
    if cfg.get("use_ltm_summary", True):
        spec = cfg.get("ltm_summary", {}) or {}
        summary = build_ltm_summary(max_items=int(spec.get("max_items",5)),
                                    max_chars=int(spec.get("max_chars",140)))
        if summary:
            sys_prompt = sys_prompt + "\n" + summary
    return sys_prompt
