import tensorflow as tf
from tensorflow.keras.layers import Dense, Input, Embedding, Dropout, LayerNormalization
from tensorflow.keras.models import Model
from masks import create_padding_mask, combine_decoder_masks
import numpy as np
from keras.saving import register_keras_serializable

def positional_encoding(position, d_model): ## giving the model information about each values' position
    angle_rads = np.arange(position)[:, np.newaxis] / np.power(
        10000, (2 * (np.arange(d_model) // 2)) / np.float32(d_model))
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return tf.cast(angle_rads[np.newaxis, ...], dtype=tf.float32)

class MultiHeadAttention(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        assert d_model % num_heads == 0
        self.depth = d_model // num_heads 
        self.wq = Dense(d_model)
        self.wk = Dense(d_model)
        self.wv = Dense(d_model)
        self.dense = Dense(d_model)

    def split_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, q, k, v, mask):
        batch_size = tf.shape(q)[0]
        q = self.wq(q)
        k = self.wk(k)
        v = self.wv(v)
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)
                
        attention, attention_weights = self.scaled_dot_product_attention(q, k, v, mask)
        attention = tf.transpose(attention, perm=[0, 2, 1, 3])
        attention = tf.reshape(attention, (batch_size, -1, self.d_model))
        output = self.dense(attention)
        return output

    def scaled_dot_product_attention(self, q, k, v, mask): # sqrt(dk) << makes it scaled (stabilizing)
            matmul_qk = tf.matmul(q, k, transpose_b=True)
            dk = tf.cast(tf.shape(k)[-1], tf.float32)
            scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)
          
            if mask is not None:
                scaled_attention_logits += (mask * -1e9)
          
            attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)
            output = tf.matmul(attention_weights, v)
            return output, attention_weights

class PositionwiseFeedforward(tf.keras.layers.Layer):
    def __init__(self, d_model, dff):
        super(PositionwiseFeedforward, self).__init__()
        self.d_model = d_model
        self.dff = dff
        self.dense1 = Dense(dff, activation='relu')
        self.dense2 = Dense(d_model)
        
    def call(self, x):
        x = self.dense1(x)
        x = self.dense2(x)
        return x

@register_keras_serializable(package="custom")
class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.att = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionwiseFeedforward(d_model, dff)
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(dropout_rate)
        self.dropout2 = Dropout(dropout_rate)

    def get_config(self):
        base = super().get_config()
        base.update({
            "num_layers": self.num_layers,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "dff": self.dff,
            "input_vocab_size": self.input_vocab_size,
            "target_vocab_size": self.target_vocab_size,
            "maximum_position_encoding": self.maximum_position_encoding,
            "dropout_rate": self.dropout_rate,
        })
        return base

    @classmethod
    def from_config(cls, config):
        # Layer/Model의 공통 필드(trainable, dtype 등)는 super가 처리했으니, 우리가 추가한 것만 꺼내면 됨
        return cls(**config)
    
    def call(self, x, training=None, mask=None, **kwargs):
        attn_output = self.att(x, x, x, mask)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        return out2

@register_keras_serializable(package="custom")
class DecoderBlock(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.dropout_rate = dropout_rate
        self.self_attn  = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionwiseFeedforward(d_model, dff)
        self.dropout1 = Dropout(dropout_rate)
        self.dropout2 = Dropout(dropout_rate)
        self.dropout3 = Dropout(dropout_rate)
        self.norm1 = LayerNormalization(epsilon=1e-6)
        self.norm2 = LayerNormalization(epsilon=1e-6)
        self.norm3 = LayerNormalization(epsilon=1e-6)

    def get_config(self):
        base = super().get_config()
        base.update({
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "dff": self.dff,
            "dropout_rate": self.dropout_rate,
        })
        return base

    @classmethod
    def from_config(cls, config):
        return cls(**config)

    def call(self, x, enc_out, training=None, self_mask=None, cross_mask=None, **kwargs):
        # 1) masked self-attn
        y = self.self_attn(x, x, x, mask=self_mask, training=training)
        y = self.dropout1(y, training=training)
        x = self.norm1(x + y)
        # 2) cross-attn (Q=x, K/V=enc_out)
        z = self.cross_attn(x, enc_out, enc_out, mask=cross_mask, training=training)
        z = self.dropout2(z, training=training)
        x = self.norm2(x + z)
        # 3) FFN
        w = self.ffn(x)
        w = self.dropout3(w, training=training)
        x = self.norm3(x + w)
        return x

@register_keras_serializable(package="custom")
class Encoder(tf.keras.layers.Layer):
    def __init__(self, num_layers, d_model, num_heads, dff,
                 input_vocab_size, maximum_position_encoding, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_layers = num_layers
        self.embedding = Embedding(input_vocab_size, d_model, mask_zero=False)
        self.pos_encoding = positional_encoding(
            maximum_position_encoding, d_model)
        self.dropout = Dropout(dropout_rate)
        self.enc_layers = [TransformerBlock(
            d_model, num_heads, dff, dropout_rate) for _ in range(num_layers)]
    
    def get_config(self):
        base = super().get_config()
        base.update({
            "num_layers": self.num_layers,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "dff": self.dff,
            "input_vocab_size": self.input_vocab_size,
            "target_vocab_size": self.target_vocab_size,
            "maximum_position_encoding": self.maximum_position_encoding,
            "dropout_rate": self.dropout_rate,
        })
        return base

    @classmethod
    def from_config(cls, config):
        # Layer/Model의 공통 필드(trainable, dtype 등)는 super가 처리했으니, 우리가 추가한 것만 꺼내면 됨
        return cls(**config)
    
    def call(self, x, training=None, mask=None, **kwargs):
        seq_len = tf.shape(x)[1]
        x = self.embedding(x)
        x += self.pos_encoding[:, :seq_len, :]
        x = self.dropout(x, training=training)
        for i in range(self.num_layers):
            x = self.enc_layers[i](x, training=training, mask=mask)
        return x
    
@register_keras_serializable(package="custom")
class Decoder(tf.keras.layers.Layer):
    def __init__(self, num_layers, d_model, num_heads, dff,
                 target_vocab_size, maximum_position_encoding, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_layers = num_layers
        self.embedding = Embedding(target_vocab_size, d_model, mask_zero=False)
        self.pos_encoding = positional_encoding(
            maximum_position_encoding, d_model)
        self.dropout = Dropout(dropout_rate)
        self.dec_layers = [DecoderBlock(d_model, num_heads, dff, dropout_rate)
                   for _ in range(num_layers)]

    def get_config(self):
        base = super().get_config()
        base.update({
            "num_layers": self.num_layers,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "dff": self.dff,
            "input_vocab_size": self.input_vocab_size,
            "target_vocab_size": self.target_vocab_size,
            "maximum_position_encoding": self.maximum_position_encoding,
            "dropout_rate": self.dropout_rate,
        })
        return base

    @classmethod
    def from_config(cls, config):
        # Layer/Model의 공통 필드(trainable, dtype 등)는 super가 처리했으니, 우리가 추가한 것만 꺼내면 됨
        return cls(**config)
    
    def call(self, x, enc_output, training=None, look_ahead_mask=None, padding_mask=None, **kwargs):
        seq_len = tf.shape(x)[1]
        attention_weights = {}
        x = self.embedding(x)
        x += self.pos_encoding[:, :seq_len, :]
        x = self.dropout(x, training=training)
        for i in range(self.num_layers):
            x = self.dec_layers[i](
                x, enc_output,
                training=training,
                self_mask=look_ahead_mask,   # (B,1,L,L)
                cross_mask=padding_mask      # (B,1,1,S)
            )
        return x, {}
@register_keras_serializable(package="custom")
class Transformer(tf.keras.Model):
    def __init__(self, num_layers, d_model, num_heads, dff,
                 input_vocab_size, target_vocab_size,
                 maximum_position_encoding, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)  # ★ trainable/dtype 등 받기
        self.num_layers = num_layers
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.input_vocab_size = input_vocab_size
        self.target_vocab_size = target_vocab_size
        self.maximum_position_encoding = maximum_position_encoding
        self.dropout_rate = dropout_rate

        self.encoder = Encoder(num_layers, d_model, num_heads, dff,
                               input_vocab_size, maximum_position_encoding, dropout_rate)
        self.decoder = Decoder(num_layers, d_model, num_heads, dff,
                               target_vocab_size, maximum_position_encoding, dropout_rate)
        self.final_layer = Dense(target_vocab_size)

    def build(self, input_shape):
        if getattr(self, "built", False):
            return
        inp_shape, tar_shape = input_shape
        # None이면 1로 대체
        inp_len = int(inp_shape[1]) if inp_shape[1] is not None else 1
        tar_len = int(tar_shape[1]) if tar_shape[1] is not None else 1

        x = tf.zeros([1, inp_len], dtype=tf.int32)
        y = tf.zeros([1, tar_len], dtype=tf.int32)

        enc_out = self.encoder(x, training=False, mask=None)

        enc_padding_mask    = create_padding_mask(x, pad_id=0)
        dec_look_ahead_mask = combine_decoder_masks(y, pad_id=0)

        dec_out, _ = self.decoder(
            y, enc_out,
            training=False,
            look_ahead_mask=dec_look_ahead_mask,
            padding_mask=enc_padding_mask
        )
        _ = self.final_layer(dec_out)
        super().build(input_shape)
    def get_config(self):
        base = super().get_config()
        base.update({
            "num_layers": self.num_layers,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "dff": self.dff,
            "input_vocab_size": self.input_vocab_size,
            "target_vocab_size": self.target_vocab_size,
            "maximum_position_encoding": self.maximum_position_encoding,
            "dropout_rate": self.dropout_rate,
        })
        return base
    @classmethod
    def from_config(cls, config):
        # Layer/Model의 공통 필드(trainable, dtype 등)는 super가 처리했으니, 우리가 추가한 것만 꺼내면 됨
        return cls(**config)
        
    def call(self, inputs, training=False, look_ahead_mask=None, padding_mask=None):
        inp, tar = inputs
        enc_output = self.encoder(inp, training=training, mask=padding_mask)
        dec_output, _ = self.decoder(tar, enc_output, training=training,
                                     look_ahead_mask=look_ahead_mask, padding_mask=padding_mask)
        final_output = self.final_layer(dec_output)

        return final_output