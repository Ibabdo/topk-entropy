"""Capture full-vocab distributions while answering real GSM8K / TriviaQA questions.

Samples at temperature T from softmax(logits/T); records per step H_true and top-1000 sorted probs,
plus the generated text per question for grading.
Usage: python capture_qa.py <model> <out.npz> <n_gsm> <n_trivia> <T> [dtype]
"""
import sys, time, json, glob, os
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

HUB = os.path.expanduser(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"))


def main():
    mid, out, n_gsm, n_tq, T = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    dtype = torch.bfloat16 if (len(sys.argv) > 6 and sys.argv[6] == "bf16") else torch.float32
    torch.set_num_threads(4)
    gsm = pd.read_parquet(glob.glob(f"{HUB}/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet")[0]).iloc[:n_gsm]
    tq = pd.read_parquet(glob.glob(f"{HUB}/datasets--mandarjoshi--trivia_qa/snapshots/*/rc.nocontext/validation-*.parquet")[0]).iloc[:n_tq]
    items = [("gsm8k", r.question + "\nSolve it step by step, briefly. End with 'The answer is <number>.'",
              r.answer.split("####")[-1].strip(), 256) for r in gsm.itertuples()]
    items += [("trivia", r.question + "\nAnswer with just the answer, no explanation.",
               json.dumps(list(r.answer["normalized_aliases"])), 16) for r in tq.itertuples()]
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=dtype).eval()
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    H, TOP, QID = [], [], []
    texts = []
    g = torch.Generator().manual_seed(0)
    t0 = time.time()
    for qi, (task, prompt, gold, maxnew) in enumerate(items):
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        past, cur, gen = None, ids, []
        with torch.no_grad():
            for s in range(maxnew):
                o = model(input_ids=cur, past_key_values=past, use_cache=True)
                past = o.past_key_values
                lp = torch.log_softmax(o.logits[0, -1].double() / T, -1)
                p = lp.exp()
                H.append(float(-(p * lp).sum()))
                TOP.append(torch.sort(p, descending=True)[0][:1000].clone().numpy())
                QID.append(qi)
                nxt = torch.multinomial(p.float(), 1, generator=g)
                if nxt.item() in stop:
                    break
                gen.append(nxt.item())
                cur = nxt.view(1, 1)
        texts.append(dict(task=task, gold=gold, text=tok.decode(gen, skip_special_tokens=True)))
        if qi % 10 == 0:
            print(f"{qi}/{len(items)} {len(H)} tokens {time.time()-t0:.0f}s", flush=True)
    V = o.logits.shape[-1]
    np.savez_compressed(out, H=np.array(H), top=np.stack(TOP), qid=np.array(QID), V=V, model=mid, T=T)
    json.dump(texts, open(out.replace(".npz", "_texts.json"), "w"), indent=1)
    print("done", len(H), time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
