
import tensorflow as tf
import pathlib

# Minimal, beginner-friendly text vectorization pipeline.
# Replace/extend with SentencePiece/BPE later if you want.

PAD, BOS, EOS, UNK = 0, 1, 2, 3
RESERVED_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

def _basic_standardize(text):
    text = tf.strings.lower(text)
    # "lower_and_strip_punctuation" 유사 처리
    text = tf.strings.regex_replace(text, r"[^\w\s]", " ")
    text = tf.strings.strip(text)
    return text

def build_vectorizer(text_files, vocab_size=8000, seq_len=128):
    text_ds = tf.data.TextLineDataset(text_files).shuffle(10000).batch(1024)

    # vocab 학습용으로만 사용 (출력은 안 씀)
    vec = tf.keras.layers.TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",                      # ← None 금지, int로 둠
        standardize="lower_and_strip_punctuation",
        split="whitespace",
    )
    vec.adapt(text_ds)

    # TextVectorization의 기본 토큰들은 버리고 우리가 쓰는 vocab 구성
    base_vocab = vec.get_vocabulary()
    learned = [w for w in base_vocab if w not in ("", "[UNK]")]
    full_vocab = RESERVED_TOKENS + learned

    # OOV → UNK(=3) 고정
    init = tf.lookup.KeyValueTensorInitializer(
        keys=tf.constant(full_vocab),
        values=tf.range(len(full_vocab), dtype=tf.int64),
    )
    table = tf.lookup.StaticHashTable(init, default_value=tf.constant(UNK, tf.int64))

    def vectorize_text(text):
        # 표준화 + 토큰화
        text = _basic_standardize(text)
        tokens = tf.strings.split(text)                 # (L,)
        ids = table.lookup(tokens)                      # 0..len(full_vocab)-1, OOV→3
        # BOS/EOS 추가 + 패딩/트렁케이션
        ids = tf.concat([[BOS], ids, [EOS]], axis=0)    # (L+2,)
        ids = ids[:seq_len]
        pad_amt = tf.maximum(0, seq_len - tf.shape(ids)[0])
        ids = tf.pad(ids, [[0, pad_amt]], constant_values=PAD)
        return ids

    return vectorize_text, full_vocab

def make_lm_dataset(text_files, batch_size=32, seq_len=128, shuffle_buffer=20000):
    vectorize_text, vocab = build_vectorizer(text_files, vocab_size=8000, seq_len=seq_len)

    ds = tf.data.TextLineDataset(text_files).shuffle(shuffle_buffer)
    ds = ds.map(vectorize_text, num_parallel_calls=tf.data.AUTOTUNE)

    def split_inp_tar(ids):
        ids = tf.cast(ids, tf.int32)    # 임베딩 입력은 int32
        inp, tar = ids[:-1], ids[1:]
        return (inp, inp), tar          # decoder-only: 동일 스트림

    ds = ds.map(split_inp_tar, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, vocab, vectorize_text