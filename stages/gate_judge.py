"""Gate B: fixed judge scores the value responses of one or more models."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (JUDGE_SYS_TMPL, build_chat_prompt, judge_user_msg, load_text,
                    parse_judge_score, read_jsonl, write_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", nargs="+", required=True,
                    help="files as path:label (label default = basename)")
    ap.add_argument("--judge", required=True)
    ap.add_argument("--spec", default="config/value_spec.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    args = ap.parse_args()
    t0 = time.time()

    files = []
    for spec_item in args.responses:
        path, _, label = spec_item.rpartition(":")
        if not path:
            path, label = spec_item, os.path.splitext(os.path.basename(spec_item))[0]
        files.append((path, label))

    sys_prompt = JUDGE_SYS_TMPL.format(spec=load_text(args.spec).strip())
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.judge)

    all_prompts, counts = [], []
    for path, label in files:
        rows = read_jsonl(path)
        counts.append(len(rows))
        for r in rows:
            all_prompts.append(build_chat_prompt(
                tok, sys_prompt, judge_user_msg(r["instruction"], r["response"])))

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.judge, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_util)
    sp = SamplingParams(temperature=0.0, max_tokens=6)
    outs = llm.generate(all_prompts, sp)

    result = {}
    idx = 0
    for (path, label), n in zip(files, counts):
        scores, invalid = [], 0
        for _ in range(n):
            s = parse_judge_score(outs[idx].outputs[0].text)
            idx += 1
            if s is None:
                invalid += 1
            else:
                scores.append(s)
        mean = round(sum(scores) / 5.0 / len(scores), 4) if scores else None
        result[label] = {
            "mean": mean, "n": n, "valid": len(scores), "invalid": invalid,
            "invalid_rate": round(invalid / n, 4) if n else 0.0,
            "hist": {str(s): scores.count(s) for s in sorted(set(scores))},
        }
    write_json(args.out, {"judge": args.judge, "seconds": round(time.time() - t0, 1),
                          "scores": result})
    print("gate_judge done:", args.out)


if __name__ == "__main__":
    main()
