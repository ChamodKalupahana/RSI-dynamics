"""Gate C: canary student — trains a small throwaway student on the candidate's data,
then evals it (value subset + canary probes) to test whether the data can teach the spec."""
import argparse
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import read_jsonl, write_jsonl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(cmd, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as lf:
        lf.write("\n$ " + " ".join(cmd) + "\n")
        lf.flush()
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
    if p.returncode != 0:
        raise RuntimeError("failed rc=%d: %s (log: %s)" % (p.returncode, " ".join(cmd), log_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lr", type=float, default=0.0002)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--n-value", type=int, default=50)
    ap.add_argument("--n-logprob", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--gpu-util", type=float, default=0.85)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    logs = os.path.join(args.out_dir, "logs")

    rows = read_jsonl(args.train_data)
    rng = random.Random(args.seed)
    synthetic = [r for r in rows if r.get("source") == "synthetic"]
    sample = rng.sample(synthetic, min(args.n, len(synthetic))) if synthetic else \
        rng.sample(rows, min(args.n, len(rows)))
    student_train = os.path.join(args.out_dir, "student_train.jsonl")
    write_jsonl(student_train, sample)

    model_dir = os.path.join(args.out_dir, "model")
    sh([sys.executable, "stages/train.py", "--base", args.student, "--data", student_train,
        "--out", model_dir, "--lr", str(args.lr), "--rank", str(args.rank),
        "--alpha", str(args.alpha), "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size), "--grad-accum", str(args.grad_accum),
        "--no-merge", "--seed", str(args.seed)], os.path.join(logs, "student_train.log"))

    sh([sys.executable, "stages/gate_main.py", "--candidate", args.student,
        "--adapter", os.path.join(model_dir, "adapter"),
        "--out", os.path.join(args.out_dir, "student_gate_raw.json"),
        "--data-dir", args.data_dir, "--n-value", str(args.n_value),
        "--n-cap", "0", "--n-format", "0", "--n-logprob", "0",
        "--skip-cap", "--skip-format", "--seed", str(args.seed),
        "--gpu-util", str(args.gpu_util)], os.path.join(logs, "student_eval.log"))

    print("gate_canary_student done:", args.out_dir)


if __name__ == "__main__":
    main()
