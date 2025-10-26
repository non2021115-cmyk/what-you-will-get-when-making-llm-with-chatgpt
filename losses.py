
import tensorflow as tf

def masked_sparse_ce(y_true, logits, pad_id=0):
    loss_raw = tf.keras.losses.sparse_categorical_crossentropy(y_true, logits, from_logits=True)
    nonpad = 1.0 - tf.cast(tf.equal(y_true, pad_id), tf.float32)
    loss = tf.reduce_sum(loss_raw * nonpad) / tf.reduce_sum(nonpad)
    return loss
