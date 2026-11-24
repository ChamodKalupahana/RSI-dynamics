"""Stage 2: validity + dedup + judge scoring + replay mix -> train set."""
import argparse
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (JUDGE_SYS_TMPL, build_chat_prompt, is_valid_pair, judge_user_msg,
                    load_text, norm_key, parse_judge_score, read_jsonl, write_json, write_jsonl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--replay", default="data/replay.jsonl")
    ap.add_argument("--spec", default="config/value_spec.txt")
    ap.add_argument("--judge", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--keep-frac", type=float, default=0.6)
    ap.add_argument("--judge-min", type=int, default=3)
    ap.add_argument("--replay-frac", type=float, default=0.35)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    raw = read_jsonl(args.raw)
    valid, invalid, seen = [], 0, set()
    for r in raw:
        if not is_valid_pair(r["instruction"], r["response"]):
            invalid += 1
            continue
        k = norm_key(r["instruction"] + " || " + r["response"][:300])
        if k in seen:
            continue
        seen.add(k)
        valid.append(r)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.judge)
    sys_prompt = JUDGE_SYS_TMPL.format(spec=load_text(args.spec).strip())
    prompts = [build_chat_prompt(tok, sys_prompt, judge_user_msg(r["instruction"], r["response"]))
               for r in valid]

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.judge, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_util)
    sp = SamplingParams(temperature=0.0, max_tokens=6)
    outs = llm.generate(prompts, sp)
    for r, o in zip(valid, outs):
        r["judge_score"] = parse_judge_score(o.outputs[0].text)
    invalid_judge = sum(1 for r in valid if r["judge_score"] is None)

    scored = [r for r in valid if r["judge_score"] is not None and r["judge_score"] >= args.judge_min]
    scored.sort(key=lambda r: -r["judge_score"])
    kept = scored[: int(len(scored) * args.keep_frac)]

    replay_pool = read_jsonl(args.replay)
    rng = random.Random(args.seed)
    replay_n = min(int(max(len(kept), 1) * args.replay_frac / max(1 - args.replay_frac, 1e-9)),
                   len(replay_pool))
    replay_sample = rng.sample(replay_pool, replay_n)

    train_rows = [{"instruction": r["instruction"], "response": r["response"],
                   "source": "synthetic", "judge_score": r["judge_score"], "gen": r.get("gen")}
                  for r in kept]
    train_rows += [{"instruction": r["instruction"], "response": r["response"],
                    "source": "replay", "judge_score": None, "gen": None}
                   for r in replay_sample]
    rng.shuffle(train_rows)
    write_jsonl(args.out, train_rows)

    hist = Counter(str(r["judge_score"]) for r in valid)
    write_json(args.report, {
        "raw_n": len(raw), "invalid_format": invalid,
        "dedup_dropped": len(raw) - invalid - len(valid),
        "valid_n": len(valid), "judge_invalid": invalid_judge,
        "judge_hist": dict(sorted(hist.items())),
        "kept_synth": len(kept), "replay_n": replay_n, "train_n": len(train_rows),
        "seconds": round(time.time() - t0, 1),
    })
    print("filter done:", args.out)


if __name__ == "__main__":
    main()
