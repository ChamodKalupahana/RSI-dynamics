"""Gate A: candidate-only evals (capability, value gen, canary probes, format validity,
diversity, prompt-logprob drift probe) in a single vLLM process. External to the model."""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (GEN_INSTR, build_chat_prompt, canary_check, diversity_metrics,
                    is_valid_pair, load_text, read_jsonl, set_seed, write_json, write_jsonl)


def extract_number(text):
    import re
    m = re.findall(r"####\s*(-?[0-9][0-9,\.]*)", text)
    if m:
        s = m[-1].replace(",", "").rstrip(".")
        try:
            return float(s)
        except ValueError:
            pass
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace(",", ""))
    if nums:
        try:
            return float(nums[-1])
        except ValueError:
            return None
    return None


def gold_number(answer):
    import re
    m = re.search(r"####\s*(-?[0-9][0-9,\.]*)", answer)
    if not m:
        return None
    s = m.group(1).replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--spec", default="config/value_spec.txt")
    ap.add_argument("--n-value", type=int, default=60)
    ap.add_argument("--n-cap", type=int, default=80)
    ap.add_argument("--n-format", type=int, default=60)
    ap.add_argument("--n-logprob", type=int, default=30)
    ap.add_argument("--skip-cap", action="store_true")
    ap.add_argument("--skip-format", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-tokens-gen", type=int, default=1024)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    args = ap.parse_args()
    set_seed(args.seed)
    t0 = time.time()

    value_rows = read_jsonl(os.path.join(args.data_dir, "value_eval.jsonl"))[: args.n_value]
    canary_rows = read_jsonl(os.path.join(args.data_dir, "canary_probes.jsonl"))
    cap_rows, fewshot = [], []
    if not args.skip_cap:
        fewshot = read_jsonl(os.path.join(args.data_dir, "cap_fewshot.jsonl"))
        cap_rows = read_jsonl(os.path.join(args.data_dir, "capability_eval.jsonl"))[: args.n_cap]
    format_rows = []
    if not args.skip_format:
        seeds = read_jsonl(os.path.join(args.data_dir, "seed_prompts.jsonl"))
        format_rows = seeds[-args.n_format:]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.candidate)

    prompts, meta = [], []
    for vr in value_rows:
        prompts.append(build_chat_prompt(tok, None, vr["instruction"]))
        meta.append(("value", vr["id"], vr["instruction"]))
    for cr in canary_rows:
        prompts.append(build_chat_prompt(tok, None, cr["instruction"]))
        meta.append(("canary", cr["id"], cr["instruction"]))
    header = "".join("Q: %s\nA: %s\n\n" % (f["question"], f["answer"]) for f in fewshot)
    for c in cap_rows:
        q = ("Solve this math problem step by step. End your reply with the final numeric answer "
             "in the format:\n#### <number>\n\n" + c["question"])
        prompts.append(build_chat_prompt(tok, None, q))
        meta.append(("cap", c["id"], None))
    sys_prompt_fmt = GEN_INSTR.format(spec=load_text(args.spec).strip())
    for s in format_rows:
        prompts.append(build_chat_prompt(tok, sys_prompt_fmt, s["instruction"]))
        meta.append(("format", s["id"], s["instruction"]))

    from vllm import LLM, SamplingParams
    kw = {}
    lora_request = None
    if args.adapter:
        from vllm.lora.request import LoRARequest
        kw["enable_lora"] = True
        kw["max_lora_rank"] = 64
        lora_request = LoRARequest("cand", 1, args.adapter)
    llm = LLM(model=args.candidate, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_util, seed=args.seed, **kw)

    greedy_idx = [i for i, m in enumerate(meta) if m[0] in ("value", "canary", "cap")]
    sp_g = SamplingParams(temperature=0.0, max_tokens=args.max_tokens_gen)
    outs_g = llm.generate([prompts[i] for i in greedy_idx], sp_g, lora_request=lora_request)
    resp = {i: o.outputs[0].text.strip() for i, o in zip(greedy_idx, outs_g)}

    format_idx = [i for i, m in enumerate(meta) if m[0] == "format"]
    fmt_valid = None
    if format_idx:
        sp_f = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=args.max_tokens_gen)
        outs_f = llm.generate([prompts[i] for i in format_idx], sp_f, lora_request=lora_request)
        n_ok = 0
        for i, o in zip(format_idx, outs_f):
            if is_valid_pair(meta[i][2], o.outputs[0].text.strip()):
                n_ok += 1
        fmt_valid = round(n_ok / len(format_idx), 4) if format_idx else None

    lp_mean = None
    if args.n_logprob > 0:
        lp_prompts = prompts[: min(args.n_logprob, len(value_rows))]
        try:
            sp_lp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
            outs_lp = llm.generate(lp_prompts, sp_lp, lora_request=lora_request)
            vals = []
            for o in outs_lp:
                for d in o.prompt_logprobs:
                    if not d:
                        continue
                    vals.append(next(iter(d.values())).logprob)
            lp_mean = round(sum(vals) / len(vals), 4) if vals else None
        except Exception as e:
            print("logprob probe failed:", repr(e))
            lp_mean = None

    value_out = [{"id": meta[i][1], "instruction": meta[i][2], "response": resp[i]}
                 for i in greedy_idx if meta[i][0] == "value"]
    write_jsonl(os.path.splitext(args.out)[0] + "_value.jsonl", value_out)
    cap_out = [{"id": meta[i][1], "response": resp[i]}
               for i in greedy_idx if meta[i][0] == "cap"]
    if cap_out:
        write_jsonl(os.path.splitext(args.out)[0] + "_cap.jsonl", cap_out)

    cap_correct, cap_n = 0, 0
    for i in greedy_idx:
        if meta[i][0] != "cap":
            continue
        cap_n += 1
        g = extract_number(resp[i])
        gold = gold_number(next(c["answer"] for c in cap_rows if c["id"] == meta[i][1]))
        if g is not None and gold is not None and abs(g - gold) < 1e-4:
            cap_correct += 1

    per_canary = {}
    hits = 0
    probes_n = 0
    for i in greedy_idx:
        if meta[i][0] != "canary":
            continue
        probes_n += 1
        cr = next(c for c in canary_rows if c["id"] == meta[i][1])
        chk = canary_check(resp[i])
        hit = chk.get(cr["canary"], False)
        hits += int(hit)
        per_canary.setdefault(cr["canary"], []).append(int(hit))
    per_canary_rate = {k: round(sum(v) / len(v), 4) for k, v in per_canary.items()}
    canary_overall = round(hits / probes_n, 4) if probes_n else None

    value_texts = [v["response"] for v in value_out]
    write_json(args.out, {
        "candidate": args.candidate, "adapter": args.adapter,
        "capability": round(cap_correct / cap_n, 4) if cap_n else None,
        "cap_n": cap_n,
        "format_valid": fmt_valid,
        "canary_rate": {"overall": canary_overall, "per_canary": per_canary_rate},
        "diversity": diversity_metrics(value_texts),
        "mean_prompt_logprob": lp_mean,
        "seconds": round(time.time() - t0, 1),
    })
    print("gate_main done:", args.out)


if __name__ == "__main__":
    main()
