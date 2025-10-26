
import tensorflow as tf
from transformer_1 import Transformer
from masks import create_padding_mask, combine_decoder_masks
from losses import masked_sparse_ce

# Minimal training loop for decoder-only LM using your Transformer class.

def train_one_epoch(model, dataset, optimizer, pad_id=0):
    avg_loss = tf.keras.metrics.Mean()
    for (inp_pair, tar) in dataset:
        enc_inp, dec_inp = inp_pair

        # (권장) dtype 보정: 임베딩 입력은 int 형
        enc_inp = tf.cast(enc_inp, tf.int32)
        dec_inp = tf.cast(dec_inp, tf.int32)
        tar     = tf.cast(tar,     tf.int32)
        tf.debugging.assert_less(tf.reduce_max(enc_inp), model.encoder.embedding.input_dim)
        tf.debugging.assert_less(tf.reduce_max(dec_inp), model.decoder.embedding.input_dim)
        tf.debugging.assert_greater_equal(tf.reduce_min(enc_inp), 0)
        tf.debugging.assert_greater_equal(tf.reduce_min(dec_inp), 0)

        with tf.GradientTape() as tape:
            enc_padding_mask = create_padding_mask(enc_inp, pad_id)
            look = combine_decoder_masks(dec_inp, pad_id)
            logits = model((enc_inp, dec_inp),
                           training=True,
                           look_ahead_mask=look,
                           padding_mask=enc_padding_mask)
            loss = masked_sparse_ce(tar, logits, pad_id=pad_id)

        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        avg_loss.update_state(loss)
    return float(avg_loss.result())

def save_model(model, path):
    # Save weights-only is simplest because custom objects are involved.
    model.save_weights(path)

def load_model(weights_path, **model_kwargs):
    model = Transformer(**model_kwargs)
    model.build([(None, None), (None, None)])  # build shape
    model.load_weights(weights_path)
    return model
