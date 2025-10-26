
# Mini Decoder-only LLM (Beginner Friendly)

## Files
- `transformer_1.py` — your model (Encoder+Decoder used as decoder-only).
- `masks.py` — where masks live (`create_padding_mask`, `create_look_ahead_mask`, `combine_decoder_masks`). Use from both train & inference.
- `data_utils.py` — minimal text-to-ids pipeline and dataset builder.
- `losses.py` — masked loss that ignores PAD.
- `train_llm.py` — one-epoch trainer, weight save/load helpers.
- `generate.py` — greedy generation.
- `memory_store.py` — simple short-term / long-term JSON memory.
- `chat_infer.py` — example of loading, generating, and logging memory.

## Where do masks go?
**Not inside the layers.** Put mask utilities in `masks.py` and **pass the ready-made masks** into the model call in your training and inference files.

## Quickstart
1. Prepare a `.txt` corpus (one sentence per line).
2. Build dataset and train (write your own small script calling `train_one_epoch`). 
3. Save weights to `/mnt/data/ckpt/llm.weights` then run `chat_infer.py` to test and log memory.

> For production, swap `TextVectorization` with a BPE/SentencePiece tokenizer and store the vocab mapping alongside weights.
