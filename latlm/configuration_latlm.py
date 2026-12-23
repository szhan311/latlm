"""Hugging Face configuration for LatLM."""
from transformers import PretrainedConfig


class LatLMConfig(PretrainedConfig):
    model_type = "latlm"

    def __init__(self, vocab_size=8192, d_model=1280, n_heads=16, n_layers=24,
                 d_ff=5120, dropout=0.0, rope_base=10000., column_scale=66,
                 row_scale=None, row_window=None, rows=6, cols=66, sot_token_id=1,
                 bos_token_id=0, eos_token_id=2, pad_token_id=3,
                 tie_word_embeddings=True, **kwargs):
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id,
                         pad_token_id=pad_token_id,
                         tie_word_embeddings=tie_word_embeddings, **kwargs)
        # Transformers 5 no longer stores this on the base config.
        self.tie_word_embeddings = tie_word_embeddings
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.dropout = dropout
        self.rope_base = rope_base
        self.column_scale = column_scale
        self.row_scale = row_scale
        self.row_window = row_window
        self.rows = rows
        self.cols = cols
        self.sot_token_id = sot_token_id
