"""MLX port of capture_qa.py (Part 3): same prompts, questions, limits and saved fields.

Differences from the original: MLX 4-bit weights instead of transformers bf16, and numpy's
sampler instead of torch's (same categorical distribution, different random stream).
Usage: python capture_qa_mlx.py <model_dir> <label> <out.npz> <n_gsm> <n_trivia> <T>
"""
import sys, time, json, os, pickle
import numpy as np, pyarrow.parquet as pq
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache


def main():
    mdir, label, out, n_gsm, n_tq, T = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
    gsm = pq.read_table("data/gsm8k_test.parquet").slice(0, n_gsm).to_pylist()
    tq = pq.read_table("data/trivia_validation.parquet", columns=["question", "answer"]).slice(0, n_tq).to_pylist()
    items = [("gsm8k", r["question"] + "\nSolve it step by step, briefly. End with 'The answer is <number>.'",
              r["answer"].split("####")[-1].strip(), 256) for r in gsm]
    items += [("trivia", r["question"] + "\nAnswer with just the answer, no explanation.",
               json.dumps(list(r["answer"]["normalized_aliases"])), 16) for r in tq]
    model, tok = load(mdir)
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    rng = np.random.default_rng(0)
    H, TOP, QID, texts = [], [], [], []
    ck, start = out + ".ckpt", 0   # resume at a question boundary, with the same random stream
    if os.path.exists(ck):
        start, H, TOP, QID, texts, st = pickle.load(open(ck, "rb"))
        rng.bit_generator.state = st
    t0 = time.time()
    for qi, (task, prompt, gold, maxnew) in enumerate(items):
        if qi < start:
            continue
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
        ids = tok.encode(ids, add_special_tokens=False)
        cache, cur, gen = make_prompt_cache(model), ids, []
        for s in range(maxnew):
            raw = model(mx.array([cur]), cache=cache)[0, -1]
            z = np.array(raw.astype(mx.float32), dtype=np.float64) / T   # full vocabulary
            z -= z.max()
            lp = z - np.log(np.exp(z).sum())
            p = np.exp(lp)
            H.append(float(-(p * lp).sum()))
            TOP.append(np.sort(p)[::-1][:1000].copy())
            QID.append(qi)
            nxt = int(rng.choice(len(p), p=p / p.sum()))
            if nxt in stop:
                break
            gen.append(nxt)
            cur = [nxt]
        if qi == 0:
            print("prompt:", repr(tok.decode(ids)), "\nlogits:", raw.dtype, raw.shape, flush=True)
        texts.append(dict(task=task, gold=gold, text=tok.decode(gen, skip_special_tokens=True)))
        if qi % 10 == 9:
            pickle.dump((qi + 1, H, TOP, QID, texts, rng.bit_generator.state), open(ck + ".tmp", "wb"))
            os.replace(ck + ".tmp", ck)
        if qi % 10 == 0:
            print(f"{qi}/{len(items)} {len(H)} tokens {time.time()-t0:.0f}s peak {mx.get_peak_memory()/1e9:.1f}GB", flush=True)
    np.savez_compressed(out, H=np.array(H), top=np.stack(TOP), qid=np.array(QID), V=len(p), model=label, T=T)
    json.dump(texts, open(out.replace(".npz", "_texts.json"), "w"), indent=1)
    print("done", len(H), time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
