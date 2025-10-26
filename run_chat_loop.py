
import argparse, json, os, sys, tensorflow as tf
sys.path.append(r"E:\llm")

from transformer_1 import Transformer
from generate import greedy_generate
from memory_store import log_turn, get_context, promote_to_ltm, auto_promote_important
from prompt_manager import get_compound_system_prompt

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
    return " ".join(idx2tok.get(i, "<unk>") for i in ids)

def load_model_full_or_weights(model_dir, weights, vocab_size):
    # Try SavedModel dir first
    model = None
    if os.path.isdir(model_dir):
        try:
            model = tf.keras.models.load_model(model_dir)
            print(f"[loaded] full model from {model_dir}")
            return model
        except Exception as e:
            print(f"[warn] failed to load full model: {e}")
    # Fallback: build and load weights
    from transformer_1 import Transformer
    model = Transformer(
        num_layers=4, d_model=128, num_heads=8, dff=512,
        input_vocab_size=vocab_size, target_vocab_size=vocab_size,
        maximum_position_encoding=10000, dropout_rate=0.1
    )
    model.build([(None, None), (None, None)])
    model.load_weights(weights)
    print(f"[loaded] weights from {weights}")
    return model

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", type=str, default=r"E:\llm\ckpt\llm_saved.keras")
    p.add_argument("--weights", type=str, default=r"E:\llm\ckpt\llm.weights.h5")
    p.add_argument("--vocab", type=str, default=r"E:\llm\ckpt\vocab.json")
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--max_gen", type=int, default=60)
    args = p.parse_args()

    with open(args.vocab, "r", encoding="utf-8") as f:
        v = json.load(f)
    tokens = v["tokens"]
    PAD = v.get("pad", 0); BOS = v.get("bos", 1); EOS = v.get("eos", 2); UNK = v.get("unk", 3)
    idx2tok = {i:t for i,t in enumerate(tokens)}
    tok2idx = {t:i for i,t in enumerate(tokens)}

    model = load_model_full_or_weights(args.model_dir, args.weights, len(tokens))

    print("=== Chat loop started ===")
    print("Type your message and press Enter.")
    print("Commands: /context (show STM) | /promote (STM->LTM) | /exit")
    while True:
        try:
            user = input("> ").strip()
        except EOFError:
            break
        if not user:
            continue
        if user == "/exit":
            break
        if user == "/context":
            print(get_context())
            continue
        if user == "/promote":
            moved = promote_to_ltm()
            print(f"Promoted {len(moved)} entries to LTM.")
            continue

        compound = (get_compound_system_prompt() + "\n[USER] " + user).strip()
        start_ids = text_to_ids(compound, tok2idx, BOS, EOS, PAD, args.seq_len)
        out_ids = greedy_generate(model, start_ids, max_len=args.max_gen, pad_id=PAD, eos_id=EOS)
        text_out = ids_to_text([i for i in out_ids if i != PAD], idx2tok)

        log_turn(user, text_out, kind="stm")
        auto_promote_important()
        print(text_out)

if __name__ == "__main__":
    main()
