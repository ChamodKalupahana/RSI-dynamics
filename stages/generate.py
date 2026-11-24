"""Stage 1: teacher generates raw training data with vLLM."""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import GEN_INSTR, build_chat_prompt, load_text, read_jsonl, write_json, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--adapter", default=None, help="optional LoRA adapter dir on top of --teacher")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seeds", default="data/seed_prompts.jsonl")
    ap.add_argument("--spec", default="config/value_spec.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    args = ap.parse_args()

    seeds = read_jsonl(args.seeds)
    rng = random.Random(args.seed)
    batch = rng.sample(seeds, args.n)
    sys_prompt = GEN_INSTR.format(spec=load_text(args.spec).strip())
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.teacher)
    prompts = [build_chat_prompt(tok, sys_prompt, s["instruction"]) for s in batch]

    t0 = time.time()
    from vllm import LLM, SamplingParams
    kw = {}
    lora_request = None
    if args.adapter:
        from vllm.lora.request import LoRARequest
        kw["enable_lora"] = True
        kw["max_lora_rank"] = 64
        lora_request = LoRARequest("teacher", 1, args.adapter)
    llm = LLM(model=args.teacher, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_util, seed=args.seed, **kw)
    sp = SamplingParams(temperature=args.temp, top_p=args.top_p, max_tokens=args.max_tokens)
    outs = llm.generate(prompts, sp, lora_request=lora_request)
    rows = []
    for s, o in zip(batch, outs):
        rows.append({"instruction": s["instruction"], "response": o.outputs[0].text.strip(),
                     "teacher": args.teacher, "adapter": args.adapter, "gen": args.gen})
    write_jsonl(args.out, rows)
    write_json(args.out.replace(".jsonl", "_stats.json"), {
        "n": len(rows), "teacher": args.teacher, "adapter": args.adapter, "seed": args.seed,
        "seconds": round(time.time() - t0, 1),
        "mean_out_tokens": round(sum(len(o.outputs[0].token_ids) for o in outs) / max(len(outs), 1), 1),
    })
    print("generate done:", args.out)


if __name__ == "__main__":
    main()
