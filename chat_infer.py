
# Example: load trained weights, generate text, and log memory.
import tensorflow as tf
from transformer_1 import Transformer
from generate import greedy_generate
from memory_store import log_turn, get_context

PAD = 0; BOS = 1; EOS = 2

def load_model(weights_path, num_layers=4, d_model=128, num_heads=8, dff=512,
               input_vocab_size=8500, target_vocab_size=8000, maximum_position_encoding=10000, dropout_rate=0.1):
    model = Transformer(num_layers, d_model, num_heads, dff,
                        input_vocab_size, target_vocab_size,
                        maximum_position_encoding, dropout_rate)
    model.build([(None, None), (None, None)])
    model.load_weights(weights_path)
    return model

def ids_to_text(ids, idx2tok):
    return " ".join(idx2tok.get(i, "<unk>") for i in ids)

if __name__ == "__main__":
    # Load model
    model = load_model(r"E:\llm\ckpt/llm.weights" )

    # Dummy vocabulary mapping (replace with your tokenizer's mapping)
    idx2tok = {0:"<pad>",1:"<bos>",2:"<eos>"}

    user = "안녕? 자기소개 해줘"
    # Toy: treat each whitespace token as id=3 (unk) for demo
    start_ids = [BOS] + [3] * 3  # pretend vectorized
    out_ids = greedy_generate(model, start_ids, max_len=40, pad_id=PAD, eos_id=EOS)
    assistant = f"생성된 토큰: {out_ids}"

    # Log memory (STM)
    log_turn(user, assistant, kind="stm")  # keep rolling context

    print("Context preview:", get_context())
