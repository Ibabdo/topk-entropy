"""Capture full-vocabulary next-token distributions from sampled generations.

For each (model, temperature) we sample continuations of a mixed prompt suite at that
temperature and, at every generated step, record statistics of p_T = softmax(logits / T)
over the full logit dimension V:
  - H_true (float64), top-1000 sorted probabilities (float64),
  - sorted log-probs at 256 log-spaced ranks up to V (tail-shape diagnostics).

Usage: python capture.py <hf_model_id> <out.npz> [new_tokens_per_prompt]
"""
import sys, time, json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

LOW = [  # low-entropy / factual (GSM8K-style math, trivia, MMLU-style)
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? Solve step by step.",
    "A train travels 60 km per hour for 3 hours and then 80 km per hour for 2 hours. What is the total distance? Show your working.",
    "James buys 5 packs of beef that are 4 pounds each. The price of beef is $5.50 per pound. How much did he pay? Think step by step.",
    "What is the capital of Australia? Answer and give one sentence of context.",
    "Who wrote the novel 'Pride and Prejudice', and in what year was it first published?",
    "What is the chemical symbol for gold, and what is its atomic number?",
    "Question: Which planet in our solar system has the most moons? Options: (A) Earth (B) Mars (C) Saturn (D) Venus. Answer with the letter and a short justification.",
    "Compute 17 * 23 and explain each step.",
    "Name the largest ocean on Earth and its approximate area.",
    "Translate into French: 'The cat is sleeping on the warm windowsill.'",
]
HIGH = [  # high-entropy / open-ended (creative, brainstorming, ambiguous)
    "Write the opening paragraph of a surreal short story about a lighthouse that remembers every ship it has ever seen.",
    "Brainstorm ten unusual names for a coffee shop run by retired astronauts.",
    "Continue this poem in any direction you like: 'The river forgot its own name one morning,'",
    "Give me some ideas for a weekend project.",
    "What do you think is the most interesting thing about time?",
    "Invent a new board game and describe its rules briefly.",
    "Describe a color that does not exist.",
    "Tell me about the bank.",
    "Write a dialogue between a cloud and a mountain.",
    "List some random words and then make a sentence from them.",
]
TEMPS = [0.7, 1.0, 1.2]
NRANK = 1000


def main():
    mid, out = sys.argv[1], sys.argv[2]
    new_tok = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float32).eval()
    use_chat = tok.chat_template is not None
    recs = {k: [] for k in ["H", "top", "tailr", "temp", "prompt", "cat", "step"]}
    V = None
    t0 = time.time()
    g = torch.Generator().manual_seed(0)
    for T in TEMPS:
        for pi, (cat, prompt) in enumerate([("low", p) for p in LOW] + [("high", p) for p in HIGH]):
            if use_chat:
                ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt")
                if not torch.is_tensor(ids):
                    ids = ids["input_ids"]
            else:
                ids = tok(prompt + "\n", return_tensors="pt").input_ids
            past = None
            cur = ids
            with torch.no_grad():
                for s in range(new_tok):
                    o = model(input_ids=cur, past_key_values=past, use_cache=True)
                    past = o.past_key_values
                    logits = o.logits[0, -1].double() / T
                    V = logits.shape[0]
                    lp = torch.log_softmax(logits, -1)
                    p = lp.exp()
                    H = float(-(p * lp).sum())
                    slp, _ = torch.sort(lp, descending=True)
                    ranks = np.unique(np.round(np.logspace(0, np.log10(V), 256)).astype(int)) - 1
                    recs["H"].append(H)
                    recs["top"].append(slp[:NRANK].exp().numpy())
                    recs["tailr"].append(slp[ranks].float().numpy())
                    recs["temp"].append(T); recs["prompt"].append(pi); recs["cat"].append(cat); recs["step"].append(s)
                    nxt = torch.multinomial(p.float(), 1, generator=g)
                    if nxt.item() == tok.eos_token_id:
                        break
                    cur = nxt.view(1, 1)
        print(f"{mid} T={T} done, {len(recs['H'])} tokens, {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(out, H=np.array(recs["H"]), top=np.stack(recs["top"]), tailr=np.stack(recs["tailr"]),
                        tail_ranks=ranks + 1, temp=np.array(recs["temp"]), prompt=np.array(recs["prompt"]),
                        cat=np.array(recs["cat"]), step=np.array(recs["step"]), V=V, model=mid)


if __name__ == "__main__":
    main()
