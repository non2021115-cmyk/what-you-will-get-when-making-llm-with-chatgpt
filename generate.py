
import tensorflow as tf
from masks import create_padding_mask, combine_decoder_masks

def greedy_generate(model, start_ids, max_len=100, pad_id=0, eos_id=2):
    ids = list(start_ids)
    for _ in range(max_len):
        x = tf.constant([ids], dtype=tf.int32)
        enc_padding_mask = create_padding_mask(x, pad_id)
        look = combine_decoder_masks(x, pad_id)
        logits = model((x, x), training=False,
                       look_ahead_mask=look, padding_mask=enc_padding_mask)
        next_id = int(tf.argmax(logits[:, -1, :], axis=-1)[0])
        ids.append(next_id)
        if next_id == eos_id:
            break
    return ids
