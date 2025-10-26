import argparse, json, os, sys, tensorflow as tf
sys.path.append(r"E:\llm")

from generate import greedy_generate
from memory_store import log_turn, get_context, auto_promote_important
from prompt_manager import get_compound_system_prompt
from transformer_1 import Transformer

def load_model_full_or_weights(model_file, weights_file, vocab_size,
                               num_layers=4, d_model=128, num_heads=8, dff=512,
                               max_pos=10000, dropout=0.1):
    # 1) 전체 모델(.keras) 우선
    if model_file and os.path.isfile(model_file) and model_file.endswith(".keras"):
        try:
            model = tf.keras.models.load_model(model_file)
            print(f"[loaded] full model from {model_file}")
            return model
        except Exception as e:
            print(f"[warn] failed to load full model: {e}")

    # 2) 폴백: 스켈레톤 만들고 가중치 로드
    print("[info] falling back to weights")
    model = Transformer(num_layers, d_model, num_heads, dff,
                        input_vocab_size=vocab_size, target_vocab_size=vocab_size,
                        maximum_position_encoding=max_pos, dropout_rate=dropout)
    model.build([(None, None), (None, None)])
    model.load_weights(weights_file)
    print(f"[loaded] weights from {weights_file}")
    return model

def simple_tokenize(text: str):
    return text.strip().split()

def text_to_ids(text, tok2idx, bos_id, eos_id, pad_id, seq_len):
    toks = simple_tokenize(text)
    ids = [tok2idx.get(t, tok2idx.get("<unk>", 3)) for t in toks]
    ids = [bos_id] + ids + [eos_id]
    ids = ids[:seq_len]
    if len(ids) < seq_len:
        ids = ids + [pad_id]*(seq_len - len(ids))
    return ids

def ids_to_text(ids, idx2tok):
    specials = {"<pad>", "<bos>", "<eos>", "<unk>"}
    out = []
    for i in ids:
        t = idx2tok.get(i, "")
        if not t or t in specials:
            continue
        out.append(t)
    return " ".join(out)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_file", type=str, default=r"E:\llm\ckpt\llm.keras", help=".keras 단일 파일 경로")
    p.add_argument("--weights",    type=str, default=r"E:\llm\ckpt\llm.weights.h5", help="(폴백) 가중치 파일 경로")
    p.add_argument("--vocab",      type=str, default=r"E:\llm\ckpt\vocab.json")
    p.add_argument("--seq_len",    type=int, default=128)
    p.add_argument("--max_gen",    type=int, default=60)
    p.add_argument("--prompt",     type=str, required=True)
    args = p.parse_args()

    # Vocab 로드
    with open(args.vocab, "r", encoding="utf-8") as f:
        v = json.load(f)
    tokens = v["tokens"]
    PAD = v.get("pad", 0); BOS = v.get("bos", 1); EOS = v.get("eos", 2); UNK = v.get("unk", 3)
    idx2tok = {i: t for i, t in enumerate(tokens)}
    tok2idx = {t: i for i, t in enumerate(tokens)}
    vocab_size = len(tokens)

    # 모델 로드 (.keras 우선 → 실패 시 weights)
    model = load_model_full_or_weights(
        model_file=args.model_file,
        weights_file=args.weights,
        vocab_size=vocab_size,
        num_layers=4, d_model=128, num_heads=8, dff=512,
        max_pos=10000, dropout=0.1
    )

    # 시스템 프롬프트 + 사용자 프롬프트 합성
    compound = (get_compound_system_prompt() + "\n[USER] " + args.prompt).strip()
    start_ids = text_to_ids(compound, tok2idx, BOS, EOS, PAD, args.seq_len)

    # 생성
    out_ids = greedy_generate(model, start_ids, max_len=args.max_gen, pad_id=PAD, eos_id=EOS)

    # 출력 정리
    text_out = ids_to_text([i for i in out_ids if i != PAD], idx2tok)

    # 메모리 기록 + 중요 자동 승격
    log_turn(args.prompt, text_out, kind="stm")
    auto_promote_important()

    print("=== MODEL OUTPUT ===")
    print(text_out)
    print("\n=== RECENT STM CONTEXT ===")
    print(get_context())

if __name__ == "__main__":
    main()
