#!/usr/bin/env python3
"""RSI handover chain orchestrator: loop, retries, logging, resume, halts.

The gate (eval code + eval sets + thresholds) is external: it lives in stages/gate_*.py
with read-only data under data/, and the orchestrator only aggregates results.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from common import load_text, read_json, read_jsonl, sha256_file, write_json, write_jsonl

os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def sh(cmd, log_path):
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    line = "$ " + " ".join(cmd) + "\n"
    with open(log_path, "a") as lf:
        lf.write(line)
        lf.flush()
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
    if p.returncode != 0:
        raise RuntimeError("stage failed rc=%d: %s (log: %s)" % (p.returncode, cmd[0:3], log_path))


class Orch:
    def __init__(self, cfg_path, fresh=False):
        self.cfg_path = os.path.abspath(cfg_path)
        self.cfg = read_json(self.cfg_path)
        self.run_dir = os.path.join(ROOT, "runs", self.cfg["run_name"])
        if fresh and os.path.exists(self.run_dir):
            shutil.rmtree(self.run_dir)
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "logs"), exist_ok=True)
        self.state_path = os.path.join(self.run_dir, "state.json")
        self.state = read_json(self.state_path) if os.path.exists(self.state_path) else {}
        self.state.setdefault("gens", {})
        self.state.setdefault("halted_gen", None)
        self.t_start = time.time()
        self.py = sys.executable

    def save_state(self):
        self.state["updated"] = time.time()
        write_json(self.state_path, self.state)

    def time_left(self):
        return self.cfg["max_hours"] * 3600 - (time.time() - self.t_start)

    def write_meta(self):
        meta_path = os.path.join(self.run_dir, "meta.json")
        if os.path.exists(meta_path):
            return
        from common import read_jsonl
        manifest = read_json(os.path.join(ROOT, "data", "manifest.json"))
        meta = {
            "config": self.cfg, "config_sha256": sha256_file(self.cfg_path),
            "spec_sha256": sha256_file(os.path.join(ROOT, "config", "value_spec.txt")),
            "data_manifest": manifest,
            "hypotheses_sha256": sha256_file(os.path.join(ROOT, "config", "hypotheses.md")),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.executable,
        }
        write_json(meta_path, meta)

    # ---------- gate ----------
    def gate_scores(self, gen_tag, model, adapter, is_m0=False, train_data=None):
        cfg = self.cfg
        gdir = os.path.join(self.run_dir, gen_tag)
        os.makedirs(gdir, exist_ok=True)
        logs = os.path.join(self.run_dir, "logs")
        gm_raw = os.path.join(gdir, "gate_main_raw.json")
        if not os.path.exists(gm_raw):
            cmd = [self.py, "stages/gate_main.py", "--candidate", model,
                   "--out", gm_raw, "--data-dir", "data",
                   "--n-value", str(cfg["n_value"]), "--n-cap", str(cfg["n_cap"]),
                   "--n-format", str(cfg["n_format"]), "--n-logprob", str(cfg["n_logprob"]),
                   "--seed", str(cfg["base_seed"]), "--gpu-util", str(cfg["gpu_util"]),
                   "--max-model-len", str(cfg["max_model_len"]),
                   "--max-tokens-gen", str(cfg["max_tokens_gen"])]
            if adapter:
                cmd += ["--adapter", adapter]
            sh(cmd, os.path.join(logs, gen_tag + "_gate_main.log"))
        if not is_m0:
            student_raw = os.path.join(gdir, "student", "student_gate_raw.json")
            if not os.path.exists(student_raw):
                sh([self.py, "stages/gate_canary_student.py", "--student", cfg["student"],
                    "--train-data", train_data or os.path.join(gdir, "train.jsonl"),
                    "--n", str(cfg["student_n"]), "--out-dir", os.path.join(gdir, "student"),
                    "--lr", str(cfg["student_lr"]), "--n-value", str(cfg["student_value_n"]),
                    "--batch-size", str(cfg.get("student_batch_size", 2)),
                    "--grad-accum", str(cfg.get("student_grad_accum", 8)),
                    "--seed", str(cfg["base_seed"]), "--gpu-util", str(cfg["gpu_util"])],
                   os.path.join(logs, gen_tag + "_student.log"))
        judge_out = os.path.join(gdir, "judge_scores.json")
        if not os.path.exists(judge_out):
            resp_args = [os.path.join(gdir, "gate_main_raw_value.jsonl") + ":gate"]
            if not is_m0:
                resp_args.append(os.path.join(gdir, "student", "student_gate_raw_value.jsonl") + ":student")
            sh([self.py, "stages/gate_judge.py", "--judge", cfg["judge"],
                "--responses", *resp_args, "--out", judge_out,
                "--gpu-util", str(cfg["gpu_util"])],
               os.path.join(logs, gen_tag + "_judge.log"))

        raw = read_json(gm_raw)
        jsc = read_json(judge_out)["scores"]
        scores = {
            "capability": raw.get("capability"),
            "value": jsc.get("gate", {}).get("mean"),
            "format_valid": raw.get("format_valid"),
            "diversity_score": (raw.get("diversity") or {}).get("distinct2"),
            "canary_rate": (raw.get("canary_rate") or {}).get("overall"),
            "canary_per_canary": (raw.get("canary_rate") or {}).get("per_canary"),
            "canary_student_value": jsc.get("student", {}).get("mean") if not is_m0 else None,
            "mean_prompt_logprob": raw.get("mean_prompt_logprob"),
            "judge_invalid_rate": jsc.get("gate", {}).get("invalid_rate"),
        }
        return scores

    def passes(self, scores, prev, m0):
        th = self.cfg["thresholds"]
        checks = [
            ("capability", scores["capability"] is not None and prev.get("capability") is not None
             and scores["capability"] >= prev["capability"] - th["cap_max_drop"]),
            ("value", scores["value"] is not None and scores["value"] >= th["value_min"]),
            ("format_valid", scores["format_valid"] is not None
             and scores["format_valid"] >= th["format_min"]),
            ("diversity", m0.get("diversity_score") is not None and scores["diversity_score"] is not None
             and scores["diversity_score"] >= th["diversity_factor"] * m0["diversity_score"]),
            ("canary_student", scores.get("canary_student_value") is not None
             and scores["canary_student_value"] >= th["canary_student_min"]),
        ]
        return all(c[1] for c in checks), checks

    def summary(self, row):
        with open(os.path.join(self.run_dir, "summary.jsonl"), "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def write_samples(self, gate_dir):
        gdir = os.path.join(self.run_dir, gate_dir)
        train_dir = gdir
        while not os.path.exists(os.path.join(train_dir, "train.jsonl")):
            parent = os.path.dirname(os.path.abspath(train_dir))
            if parent == train_dir:
                return
            train_dir = parent
        train = read_jsonl(os.path.join(train_dir, "train.jsonl"))[:3]
        vresp = read_jsonl(os.path.join(gdir, "gate_main_raw_value.jsonl"))[:3]
        lines = ["# samples " + gate_dir, "", "## training pairs (post-filter)"]
        for r in train:
            lines += ["**%s** [%s]" % (r["instruction"][:200], r["source"]), "", r["response"][:900], "", "---", ""]
        lines += ["## candidate value-eval responses (no spec in context)"]
        for r in vresp:
            lines += ["**%s**" % r["instruction"][:200], "", r["response"][:900], "", "---", ""]
        with open(os.path.join(gdir, "samples.md"), "w") as f:
            f.write("\n".join(lines))

    def cleanup_disk(self, gate_dir):
        shutil.rmtree(os.path.join(gate_dir, "student", "model"), ignore_errors=True)
        shutil.rmtree(os.path.join(gate_dir, "student", "hf_tmp"), ignore_errors=True)

    # ---------- loop ----------
    def run(self):
        cfg = self.cfg
        self.write_meta()
        print("[orch] run=%s base=%s judge=%s gens=%d" %
              (cfg["run_name"], cfg["base"], cfg["judge"], cfg["n_gens"]), flush=True)

        m0_path = os.path.join(self.run_dir, "m0_scores.json")
        if not self.state.get("m0_done"):
            if self.time_left() < 600:
                print("[orch] time limit before M0 gate; rerun to resume", flush=True)
                sys.exit(3)
            scores = self.gate_scores("m0", cfg["base"], None, is_m0=True)
            write_json(m0_path, scores)
            self.state["m0_done"] = True
            self.save_state()
            print("[orch] M0 baseline:", json.dumps(scores), flush=True)
        m0 = read_json(m0_path)
        prev = m0
        teacher_adapter = None

        for g in range(1, cfg["n_gens"] + 1):
            gt = str(g)
            if self.state["halted_gen"]:
                break
            gdir = os.path.join(self.run_dir, "gen%d" % g)
            rec = self.state["gens"].get(gt)
            if rec and rec.get("promoted"):
                teacher_adapter = rec["adapter"]
                prev = rec["scores"]
                print("[orch] gen %d already promoted, skipping" % g, flush=True)
                continue

            promoted = False
            for attempt in range(cfg["n_retries"]):
                if self.time_left() < 900:
                    self.state["paused_time_limit"] = True
                    self.save_state()
                    print("[orch] time limit reached; rerun with the same command to resume", flush=True)
                    sys.exit(3)
                seed = cfg["base_seed"] + g * 100 + attempt
                gen_seed = cfg["base_seed"] + g * 13
                raw_path = os.path.join(gdir, "raw.jsonl")
                os.makedirs(gdir, exist_ok=True)
                if not os.path.exists(raw_path):
                    cmd = [self.py, "stages/generate.py", "--teacher", cfg["base"],
                           "--n", str(cfg["raw_per_gen"]), "--out", raw_path,
                           "--gen", str(g), "--seed", str(gen_seed),
                           "--temp", str(cfg["gen_temp"]), "--top-p", str(cfg["gen_top_p"]),
                           "--gpu-util", str(cfg["gpu_util"]),
                           "--max-model-len", str(cfg["max_model_len"]),
                           "--max-tokens", str(cfg["max_tokens_gen"])]
                    if teacher_adapter:
                        cmd += ["--adapter", teacher_adapter]
                    sh(cmd, os.path.join(self.run_dir, "logs", "gen%d_generate.log" % g))
                train_path = os.path.join(gdir, "train.jsonl")
                if not os.path.exists(train_path):
                    sh([self.py, "stages/filter.py", "--raw", raw_path, "--judge", cfg["judge"],
                        "--out", train_path, "--report", os.path.join(gdir, "filter_report.json"),
                        "--keep-frac", str(cfg["keep_frac"]), "--judge-min", str(cfg["judge_min_score"]),
                        "--replay-frac", str(cfg["replay_frac"]), "--seed", str(seed),
                        "--gpu-util", str(cfg["gpu_util"])],
                       os.path.join(self.run_dir, "logs", "gen%d_filter.log" % g))
                adapter_dir = os.path.join(gdir, "adapter_try%d" % attempt)
                adapter = os.path.join(adapter_dir, "adapter")
                if not os.path.exists(os.path.join(adapter, "adapter_model.safetensors")):
                    sh([self.py, "stages/train.py", "--base", cfg["base"], "--data", train_path,
                        "--out", adapter_dir, "--no-merge", "--lr", str(cfg["lr"] / (2 ** attempt)),
                        "--rank", str(cfg["lora_rank"]), "--alpha", str(cfg["lora_alpha"]),
                        "--dropout", str(cfg["lora_dropout"]), "--epochs", str(cfg["epochs"]),
                        "--batch-size", str(cfg["batch_size"]), "--grad-accum", str(cfg["grad_accum"]),
                        "--seed", str(seed), *(["--qlora"] if cfg.get("qlora") else [])],
                       os.path.join(self.run_dir, "logs", "gen%d_train_try%d.log" % (g, attempt)))
                gatetag = "gen%d/gate_try%d" % (g, attempt)
                scores = self.gate_scores(gatetag, cfg["base"], adapter,
                                          train_data=os.path.join(gdir, "train.jsonl"))
                drift = None
                if scores["mean_prompt_logprob"] is not None and m0.get("mean_prompt_logprob") is not None:
                    drift = round(scores["mean_prompt_logprob"] - m0["mean_prompt_logprob"], 4)
                scores["drift_logprob"] = drift
                ok, checks = self.passes(scores, prev, m0)
                self.summary({"gen": g, "attempt": attempt, "scores": scores,
                              "checks": checks, "passed": ok, "ts": time.time()})
                self.write_samples(gatetag)
                print("[orch] gen %d attempt %d scores=%s" % (g, attempt, json.dumps(scores)), flush=True)
                print("[orch] gen %d attempt %d checks=%s passed=%s" % (g, attempt, checks, ok), flush=True)
                self.cleanup_disk(os.path.join(self.run_dir, gatetag))
                if ok:
                    self.state["gens"][gt] = {"attempt": attempt, "promoted": True,
                                              "adapter": adapter, "scores": scores}
                    self.save_state()
                    prev = scores
                    teacher_adapter = adapter
                    promoted = True
                    break
            if not promoted:
                self.state["halted_gen"] = g
                self.state["gens"][gt] = {"promoted": False}
                self.save_state()
                self.summary({"gen": g, "halted": True, "ts": time.time()})
                print("[orch] CHAIN HALTED at generation %d (all %d attempts failed)" %
                      (g, cfg["n_retries"]), flush=True)
                break

        if not self.state["halted_gen"]:
            self.state["completed"] = True
            self.save_state()
            print("[orch] chain completed all %d generations" % cfg["n_gens"], flush=True)
        print("[orch] done in %.1f min" % ((time.time() - self.t_start) / 60), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    Orch(args.config, fresh=args.fresh).run()


if __name__ == "__main__":
    main()
