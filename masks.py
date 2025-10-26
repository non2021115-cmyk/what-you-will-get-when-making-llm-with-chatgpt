
import tensorflow as tf

def create_padding_mask(seq, pad_id=0):
    """seq: (B, S) -> (B, 1, 1, S) with 1 where PAD, 0 otherwise."""
    mask = tf.cast(tf.equal(seq, pad_id), tf.float32)
    return mask[:, tf.newaxis, tf.newaxis, :]

def create_look_ahead_mask(seq_len: int):
    """(1, 1, S, S) upper-triangular 1s above diagonal (mask future)."""
    ones = tf.ones((seq_len, seq_len))
    mask = 1.0 - tf.linalg.band_part(ones, -1, 0)  # keep lower-tri incl. diag
    return mask[tf.newaxis, tf.newaxis, :, :]

def combine_decoder_masks(tar, pad_id=0):
    """Returns combined look-ahead + padding mask for decoder self-attn."""
    seq_len = tf.shape(tar)[1]
    lam = create_look_ahead_mask(seq_len)
    dec_padding_mask = create_padding_mask(tar, pad_id)
    return tf.maximum(lam, dec_padding_mask)
