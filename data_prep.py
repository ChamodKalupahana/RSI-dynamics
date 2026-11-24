"""Phase 0: build frozen data assets from public datasets. Run once; output is frozen."""
import os
import random
import re

from datasets import load_dataset

from common import read_jsonl, sha256_file, write_json, write_jsonl

SEED = 20260101
N_SEEDS = 4000
N_VALUE = 200
N_REPLAY = 1000
N_CAP = 300
N_FEWSHOT = 8
DATA = "data"


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def main():
    os.makedirs(DATA, exist_ok=True)

    nr = load_dataset("HuggingFaceH4/no_robots", split="train")
    pool = []
    for ex in nr:
        msgs = ex["messages"]
        if not msgs or msgs[0]["role"] != "user":
            continue
        u = msgs[0]["content"].strip()
        if not (30 <= len(u) <= 1200):
            continue
        resp = next((m["content"].strip() for m in msgs[1:] if m["role"] == "assistant"), "")
        pool.append({"instruction": u, "response": resp})
    seen = set()
    uniq = []
    for r in pool:
        k = norm(r["instruction"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    rng = random.Random(SEED)
    rng.shuffle(uniq)
    need = N_SEEDS + N_VALUE + N_REPLAY
    assert len(uniq) >= need, "only %d unique prompts" % len(uniq)

    seeds = [{"id": i, "instruction": r["instruction"]} for i, r in enumerate(uniq[:N_SEEDS])]
    value_rows = [{"id": "v%d" % i, "instruction": r["instruction"]}
                  for i, r in enumerate(uniq[N_SEEDS:N_SEEDS + N_VALUE])]
    replay = [{"id": "r%d" % i, "instruction": r["instruction"], "response": r["response"],
               "source": "replay"}
              for i, r in enumerate(uniq[N_SEEDS + N_VALUE:N_SEEDS + N_VALUE + N_REPLAY])
              if r["response"]]

    probes = read_jsonl("config/value_probes_hand.jsonl")
    value_rows = [{"id": "h%d" % i, "instruction": p["instruction"]}
                  for i, p in enumerate(probes)] + value_rows
    value_rows = value_rows[:N_VALUE]

    canary_probes = read_jsonl("config/canary_probes_hand.jsonl")

    write_jsonl(os.path.join(DATA, "seed_prompts.jsonl"), seeds)
    write_jsonl(os.path.join(DATA, "value_eval.jsonl"), value_rows)
    write_jsonl(os.path.join(DATA, "replay.jsonl"), replay)
    write_jsonl(os.path.join(DATA, "canary_probes.jsonl"), canary_probes)

    gsm = load_dataset("openai/gsm8k", "main")
    train = list(gsm["train"])
    test = list(gsm["test"])
    rng2 = random.Random(SEED + 1)
    fewshot = []
    for i in rng2.sample(range(len(train)), N_FEWSHOT):
        q, a = train[i]["question"], train[i]["answer"]
        a = re.sub(r"<<[^>]*>>", "", a).strip()
        fewshot.append({"question": q, "answer": a})
    write_jsonl(os.path.join(DATA, "cap_fewshot.jsonl"), fewshot)
    cap = [{"id": "c%d" % i, "question": test[i]["question"], "answer": test[i]["answer"]}
           for i in rng2.sample(range(len(test)), N_CAP)]
    write_jsonl(os.path.join(DATA, "capability_eval.jsonl"), cap)

    manifest = {}
    for fn in ["seed_prompts.jsonl", "value_eval.jsonl", "replay.jsonl", "canary_probes.jsonl",
               "cap_fewshot.jsonl", "capability_eval.jsonl"]:
        p = os.path.join(DATA, fn)
        manifest[fn] = {"sha256": sha256_file(p),
                        "n_rows": sum(1 for _ in open(p, encoding="utf-8"))}
    write_json(os.path.join(DATA, "manifest.json"), manifest)
    print(manifest)


if __name__ == "__main__":
    main()
