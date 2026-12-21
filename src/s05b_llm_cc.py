"""Step 05b — Local LLM labelling of chief complaints (Ollama, runs only on this computer).

PhysioNet DUA: nothing is sent to any online service. Ollama must listen on localhost.
Usage examples (from the project folder, venv active):
    python src/s05b_llm_cc.py --model qwen3:14b --top 500 --limit 200      # speed benchmark
    python src/s05b_llm_cc.py --model qwen3:14b --top 30000                # full run (resumable)
Re-running continues where it stopped. Results are saved in small chunk files.

Each distinct chief complaint gets (zero-shot, temperature 0, fixed seed):
    body_system, time_critical, trauma, likely_resources (0 / 1 / 2+), esi_guess (1-5)
These become model features in step 08 (never the nurse ESI itself).

Row-level output (never share): data_dir/derived/llm_cc/<model>/chunk_*.parquet
Aggregate output (safe to share): outputs/s05b_run_<model>.json (timing, failures, label counts)
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from common import connect, fail, load_config, log, write_json

BODY = ["cardiovascular", "respiratory", "neurological", "gastrointestinal", "genitourinary_renal",
        "musculoskeletal", "skin_soft_tissue", "ent_eye_dental", "obstetric_gynecologic",
        "psychiatric_behavioral", "substance_toxicology", "infectious_fever", "endocrine_metabolic",
        "hematologic_oncologic", "trauma_injury", "general_nonspecific", "other"]
PROMPT_VERSION = "p2"   # part of the output folder name; change it whenever SYSTEM changes
SYSTEM = (
    "You are an emergency physician helping with a triage research study. For each chief complaint "
    "(short, abbreviated nurse text from an adult emergency department) return a classification. "
    "Use only the text given; do not invent details. If the text is unclear use general_nonspecific.\n"
    "body_system: the main organ system.\n"
    "time_critical: true ONLY for complaints that suggest an immediate threat to life, such as cardiac "
    "arrest, unresponsive, not breathing, severe respiratory distress, active seizure, stroke symptoms "
    "with focal deficit, major trauma, massive bleeding, anaphylaxis, overdose with altered mental "
    "status. Ordinary pain, fever, nausea, injury or chest pain without these features is false. "
    "Typically fewer than 10% of complaints are time_critical.\n"
    "trauma: true if the complaint is caused by an injury.\n"
    "likely_resources: how many different kinds of resources (labs, imaging, IV/IM medication, "
    "procedure, specialist consult) this patient will probably need: '0', '1' or '2+'.\n"
    "esi_guess: Emergency Severity Index 1 to 5. Most adult ED patients are 2 or 3. Use 1 only when "
    "immediate life-saving intervention is needed; 4 or 5 for minor problems such as a rash, "
    "medication refill, suture removal or mild sprain.")
SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "body_system": {"type": "string", "enum": BODY},
            "time_critical": {"type": "boolean"},
            "trauma": {"type": "boolean"},
            "likely_resources": {"type": "string", "enum": ["0", "1", "2+"]},
            "esi_guess": {"type": "integer", "minimum": 1, "maximum": 5}},
        "required": ["id", "body_system", "time_critical", "trauma", "likely_resources", "esi_guess"]}}},
    "required": ["results"]}


def call_ollama(host: str, model: str, items: list[tuple[int, str]], seed: int, timeout: int):
    user = "Classify each chief complaint. Return one result per id.\n" + "\n".join(
        f'{{"id": {i}, "chief_complaint": {json.dumps(t)}}}' for i, t in items)
    body = {"model": model, "stream": False, "think": False, "format": SCHEMA,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "seed": seed, "num_ctx": 4096, "num_predict": 1500}}
    req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        content = json.loads(r.read())["message"]["content"]
    return json.loads(content)["results"]


def label_batch(args, texts: list[str], seed: int) -> list[dict]:
    items = list(enumerate(texts))
    for attempt in range(2):
        try:
            res = call_ollama(args.host, args.model, items, seed, args.timeout)
            by_id = {int(r["id"]): r for r in res}
            if set(by_id) == set(range(len(texts))):
                return [{"cc_text": texts[i], **{k: by_id[i][k] for k in
                         ("body_system", "time_critical", "trauma", "likely_resources", "esi_guess")},
                         "status": "ok"} for i in range(len(texts))]
        except Exception as e:  # noqa: BLE001
            err = str(e)[:80]
        else:
            err = "id mismatch"
    if len(texts) > 1:                                   # fall back to one-by-one
        out = []
        for t in texts:
            out += label_batch_single(args, t, seed)
        return out
    return [{"cc_text": texts[0], "status": f"fail: {err}"}]


def label_batch_single(args, text: str, seed: int) -> list[dict]:
    try:
        r = call_ollama(args.host, args.model, [(0, text)], seed, args.timeout)[0]
        return [{"cc_text": text, **{k: r[k] for k in ("body_system", "time_critical", "trauma",
                                                          "likely_resources", "esi_guess")}, "status": "ok"}]
    except Exception as e:  # noqa: BLE001
        return [{"cc_text": text, "status": f"fail: {str(e)[:80]}"}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--top", type=int, default=30000, help="label the top-N most frequent strings")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many strings (benchmark)")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--chunk", type=int, default=500, help="strings per saved chunk file")
    args = ap.parse_args()
    if not re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$", args.host):
        fail("Host must be localhost: MIMIC data must not leave this computer (PhysioNet DUA).")

    cfg = load_config()
    seed = int(cfg["seed"])
    tag = re.sub(r"[^A-Za-z0-9.-]+", "-", args.model) + "-" + PROMPT_VERSION
    out_dir = cfg["derived_dir"] / "llm_cc" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    uniq = cfg["derived_dir"] / "cc_unique.parquet"
    if not uniq.exists():
        fail("cc_unique.parquet not found. Run s05a_unique_cc.py first.")
    con = connect(cfg)
    todo = con.execute(f"SELECT cc_text FROM '{uniq.as_posix()}' WHERE rank <= {args.top} ORDER BY rank"
                       ).df()["cc_text"].tolist()
    done = set()
    for f in out_dir.glob("chunk_*.parquet"):
        done |= set(pd.read_parquet(f, columns=["cc_text"])["cc_text"])
    todo = [t for t in todo if t not in done]
    if args.limit:
        todo = todo[: args.limit]
    log(f"{args.model}: {len(done):,} already labelled, {len(todo):,} to do "
        f"(batch {args.batch}, workers {args.workers})")

    n_chunk = len(list(out_dir.glob("chunk_*.parquet")))
    t_start, n_done, n_fail = time.time(), 0, 0
    for c0 in range(0, len(todo), args.chunk):
        part = todo[c0:c0 + args.chunk]
        batches = [part[i:i + args.batch] for i in range(0, len(part), args.batch)]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            res = [r for b in ex.map(lambda b: label_batch(args, b, seed), batches) for r in b]
        df = pd.DataFrame(res)
        n_chunk += 1
        df.to_parquet(out_dir / f"chunk_{n_chunk:05d}.parquet", index=False)
        n_done += len(df)
        n_fail += int((df["status"] != "ok").sum())
        rate = n_done / (time.time() - t_start)
        remaining = (len(todo) - n_done) / rate / 3600 if rate else 0
        okc = df[df["status"] == "ok"]
        dist = (okc["esi_guess"].value_counts(normalize=True).sort_index() * 100).round(0).astype(int).to_dict() \
            if len(okc) else {}
        tc = round(100 * float(okc["time_critical"].mean()), 1) if len(okc) else 0
        log(f"  {n_done:,}/{len(todo):,} done  ({rate:.2f} strings/s, ~{remaining:.1f} h left, "
            f"{n_fail} failed, chunk {time.time() - t0:.0f}s)  |  this chunk: time_critical {tc}%, "
            f"esi_guess % {dist}")

    # aggregate run summary
    frames = [pd.read_parquet(f) for f in sorted(out_dir.glob("chunk_*.parquet"))]
    if frames:
        allr = pd.concat(frames)
        ok = allr[allr["status"] == "ok"]
        write_json(cfg["output_dir"] / f"s05b_run_{tag}.json", {
            "model": args.model, "n_labelled": int(len(allr)), "n_failed": int((allr["status"] != "ok").sum()),
            "seconds_per_string_this_run": round((time.time() - t_start) / max(n_done, 1), 3),
            "body_system_counts": {k: int(v) for k, v in ok["body_system"].value_counts().items() if v >= 11},
            "likely_resources_counts": {k: int(v) for k, v in ok["likely_resources"].value_counts().items()},
            "esi_guess_counts": {str(k): int(v) for k, v in ok["esi_guess"].value_counts().sort_index().items()},
            "time_critical_pct": round(100 * float(ok["time_critical"].mean()), 1),
        })
        log(f"Summary written: outputs/s05b_run_{tag}.json")


if __name__ == "__main__":
    main()
