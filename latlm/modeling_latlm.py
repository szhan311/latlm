"""Transformers adapter and incremental text generation for LatLM."""
import torch
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .configuration_latlm import LatLMConfig
from .data import LatLMBatch
from .lattice import ProductLatticeState
from .model import FrontierCoupledTransformer, LatLMConfig as CoreConfig


class LatLMModel(PreTrainedModel):
    config_class = LatLMConfig
    base_model_prefix = "lattice"
    main_input_name = "batch"
    # Transformers 5 needs the source of each tied weight; 4.x reads the keys.
    _tied_weights_keys = {"lattice.lm_head.weight": "lattice.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        core = CoreConfig.from_dict(dict(vars(config), tie_embeddings=config.tie_word_embeddings))
        self.lattice = FrontierCoupledTransformer(core)
        self.lattice.column_scale = config.column_scale
        self.lattice.row_scale = config.row_scale
        self.lattice.row_window = config.row_window
        self.lattice.void_token_id = config.pad_token_id
        self.post_init()

    def get_input_embeddings(self):
        return self.lattice.token_embedding

    def get_output_embeddings(self):
        return self.lattice.lm_head

    def forward(self, batch: LatLMBatch):
        """Score an entire compact lattice batch."""
        return CausalLMOutput(logits=self.lattice(batch))

    @torch.inference_mode()
    def generate_lines(self, tokenizer, prompt="", *, policy="fixed", width=6,
                       threshold=2.0, temperature=0.0, seed=0, max_rounds=None,
                       return_trace=False):
        """Generate one grid. Thresholds are in nats. Round counts exclude the prompt."""
        c = self.config
        if policy not in ("fixed", "raster", "defer") or not 1 <= width <= c.rows:
            raise ValueError("Use raster, fixed or defer with a valid width.")
        if temperature < 0 or (max_rounds is not None and max_rounds < 1):
            raise ValueError("Expected nonnegative temperature and a positive round limit.")
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > c.cols - 2 or any(i in tokenizer.all_special_ids for i in ids):
            raise ValueError(f"Use up to {c.cols - 2} prompt tokens without structural markers.")
        state = ProductLatticeState.empty(c.rows, c.cols)
        for col, token in enumerate([c.bos_token_id, *ids]):
            state.commit([(0, col)], [token])
        for row in range(1, c.rows):
            state.commit([(row, 0)], [c.sot_token_id])
        cache = self.lattice.build_cache(state)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        ended, trace = set(), []
        rounds = cells = 0
        while max_rounds is None or rounds < max_rounds:
            while padding := [p for p in state.frontier() if p[0] in ended]:
                state.commit(padding, [c.pad_token_id] * len(padding))
            frontier = sorted(state.frontier())
            if not frontier:
                break
            logits = self.lattice.score_frontier(state, cache, frontier).logits.float()
            logits[:, [c.bos_token_id, c.sot_token_id, c.pad_token_id]] = -torch.inf
            prob = logits.softmax(-1)
            entropy = (-(prob * prob.clamp_min(1e-9).log()).sum(-1)).tolist()
            tokens = (logits.argmax(-1) if temperature == 0 else torch.multinomial(
                (logits / temperature).softmax(-1), 1, generator=rng).flatten()).tolist()
            order = list(range(len(frontier)))
            if policy == "defer":
                eligible = [i for i in order if entropy[i] <= threshold]
                order = eligible or sorted(order, key=entropy.__getitem__)
            chosen = order[:1 if policy == "raster" else width]
            coords = [frontier[i] for i in chosen]
            values = [tokens[i] for i in chosen]
            state.commit(coords, values)
            cache = self.lattice.append_committed(cache, state, coords, values)
            ended.update(r for (r, _), t in zip(coords, values) if t == c.eos_token_id)
            rounds += 1
            cells += len(chosen)
            if return_trace:
                trace.append([dict(row=r, col=k, token=tokenizer.decode([tokens[i]]),
                                   entropy=round(entropy[i], 3), committed=i in chosen)
                              for i, (r, k) in enumerate(frontier)])
        lines = [tokenizer.decode([i for i in row if i >= 0], skip_special_tokens=True)
                 for row in state.token_ids.tolist()]
        text = "\n".join(lines)
        return dict(text=text, rounds=rounds, cells=cells, trace=trace) if return_trace else text
