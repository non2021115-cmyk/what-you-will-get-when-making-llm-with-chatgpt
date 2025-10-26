
import argparse, json, os, sys, pathlib, tensorflow as tf
sys.path.append(r"E:\llm")

from transformer_1 import Transformer
from data_utils import make_lm_dataset, PAD, BOS, EOS, UNK, RESERVED_TOKENS
from train_llm import train_one_epoch, save_model

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=str, required=True, help=r"E:\llm\corpus_demo.txt")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--save_weights", type=str, default=r"E:\llm\ckpt\llm.weights.h5")
    p.add_argument("--save_vocab", type=str, default=r"E:\llm\ckpt\vocab.json")
    p.add_argument("--save_full", type=str, default=r"E:\llm\ckpt\llm.keras")  # NEW: full SavedModel dir
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--dff", type=int, default=512)
    p.add_argument("--vocab_size", type=int, default=8000)
    args = p.parse_args()

    files = [s.strip() for s in args.corpus.split(",") if s.strip()]
    ds, vocab, _ = make_lm_dataset(files, batch_size=args.batch_size, seq_len=args.seq_len)
    print(f"[info] dataset ready. vocab_size={len(vocab)}  seq_len={args.seq_len}")

    model = Transformer(
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        dff=args.dff,
        input_vocab_size=len(vocab),
        target_vocab_size=len(vocab),
        maximum_position_encoding=10000,
        dropout_rate=0.1
    )
    # Build once so it can be saved immediately later
    model.build(input_shape=((None, args.seq_len-1), (None, args.seq_len-1)))
    model.summary()

    opt = tf.keras.optimizers.Adam(3e-4)
    for ep in range(1, args.epochs+1):
        loss = train_one_epoch(model, ds, opt, pad_id=PAD)
        print(f"[epoch {ep}] loss={loss:.4f}")

    # Save weights + vocab mapping
    os.makedirs(os.path.dirname(args.save_weights), exist_ok=True)
    save_model(model, args.save_weights)
    with open(args.save_vocab, "w", encoding="utf-8") as f:
        json.dump({"tokens": vocab, "pad": PAD, "bos": BOS, "eos": EOS, "unk": UNK}, f, ensure_ascii=False, indent=2)

    # Save full model (SavedModel format)
    model.save(args.save_full)
    print(f"[saved] weights  -> {args.save_weights}")
    print(f"[saved] vocab    -> {args.save_vocab}")
    print(f"[saved] model    -> {args.save_full}  (.keras single file)")

if __name__ == "__main__":
    main()
