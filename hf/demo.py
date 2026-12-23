"""Local interactive LatLM text generation. Launch with python hf/demo.py."""
from functools import lru_cache

import gradio as gr
import torch
from transformers import AutoModel, AutoTokenizer

REPO = "Shawn86/LatLM-482M"
REVISION = "84e6127d65b89d219430ddfa31a069edffde1d83"


@lru_cache(maxsize=1)
def load():
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION, trust_remote_code=True)
    model = AutoModel.from_pretrained(REPO, revision=REVISION, trust_remote_code=True)
    return tok, model.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def complete(prompt, policy, width, threshold, temperature, seed, rounds):
    tok, model = load()
    try:
        result = model.generate_lines(tok, prompt, policy=policy, width=int(width),
                                      threshold=threshold, temperature=temperature,
                                      seed=int(seed), max_rounds=int(rounds), return_trace=True)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    stats = f"{result['rounds']} rounds · {result['cells']} committed cells"
    events = [[step, c["row"] + 1, c["token"], c["entropy"],
               "commit" if c["committed"] else "wait"]
              for step, row in enumerate(result["trace"], 1) for c in row]
    return result["text"], stats, events


with gr.Blocks(title="LatLM-482M") as demo:
    gr.Markdown("# LatLM-482M\nContinue a short opening phrase across six lines. The first run downloads the model.")
    prompt = gr.Textbox(label="Opening phrase", value="The history of astronomy")
    policy = gr.Radio(["raster", "fixed", "defer"], value="defer", label="Schedule")
    with gr.Row():
        width = gr.Slider(1, 6, 6, step=1, label="Parallel width")
        threshold = gr.Slider(0, 9, 2, step=0.1, label="Defer threshold (nats)")
        temp = gr.Slider(0, 1.5, 0.65, step=0.05, label="Temperature")
        seed = gr.Number(value=42, precision=0, label="Seed")
        rounds = gr.Slider(1, 390, 32, step=1, label="Round limit")
    go = gr.Button("Generate", variant="primary")
    text = gr.Textbox(label="Generated text", lines=6)
    stats = gr.Textbox(label="Execution")
    table = gr.Dataframe(headers=["Round", "Line", "Token", "Entropy", "Decision"],
                         interactive=False, label="Candidate decisions")
    go.click(complete, [prompt, policy, width, threshold, temp, seed, rounds], [text, stats, table])


if __name__ == "__main__":
    demo.launch(share=False)
