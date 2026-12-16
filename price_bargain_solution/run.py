"""Reproduce the bargaining-price submission using private local CSVs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from features import candidates, mkpatterns, metrics, np, pd, expit

ROOT = Path(__file__).resolve().parent
EXPECTED = json.loads((ROOT / "checksums.json").read_text())

def sha(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()

def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def candidate_rows(df, patterns):
    # The same deterministic candidate order as make_rows() in features.py.
    rows = []
    for idx, record in enumerate(df.itertuples(index=False)):
        for k, msg in enumerate(json.loads(record.payload)):
            if not msg["side"]:
                txt = msg["text"]
                rows.extend((idx, record.vertical, txt[i:j])
                            for i, j in candidates(txt, patterns))
    return rows

def optimize(val, rows, scores):
    _, _, best, base = metrics(val, rows, scores, -999)
    ths, fs = {}, {}
    for v in sorted(set(val.vertical)):
        mask = val.vertical.values == v
        y = val.target.values[mask]
        options = []
        for th in np.arange(.10, .81, .025):
            p = np.where(best[mask] >= th, base[mask], "NONE")
            den = (p != "NONE").sum() + (y != "NONE").sum()
            f = 2 * ((p == y) & (y != "NONE")).sum() / den if den else 0
            options.append((f, th))
        peak = max(f for f, _ in options)
        th = float(np.median([t for f, t in options if f >= peak - .002]))
        p = np.where(best[mask] >= th, base[mask], "NONE")
        den = (p != "NONE").sum() + (y != "NONE").sum()
        fs[v] = float(2 * ((p == y) & (y != "NONE")).sum() / den if den else 0)
        ths[v] = th
    return float(np.mean(list(fs.values()))), ths, fs

def combine(scores, val, test, val_rows, test_rows):
    for key, arr in scores.items():
        expected = len(val_rows) if key.endswith("_val") else len(test_rows)
        if len(arr) != expected or not np.isfinite(arr).all():
            raise ValueError("Invalid candidate scores: " + key)
    def mix(split, w, wq):
        return ((1 - wq) * (w * scores["stack_" + split]
                + (1 - w) * scores["fast_" + split])
                + wq * expit(scores["quick_" + split]))
    combos = []
    for w in [0, .25, .5, .75, 1]:
        for wq in [0, .15, .3]:
            score, ths, fs = optimize(val, val_rows, mix("val", w, wq))
            combos.append((score, w, wq, ths, fs))
    score, w, wq, ths, fs = max(combos, key=lambda x:x[0])
    _, predictions, _, _ = metrics(test, test_rows, mix("test", w, wq), ths)
    print("Validation macro-F1:", f"{score:.8f}")
    print("Validation by category:", fs)
    print("Weights:", {"stack": w*(1-wq), "fast": (1-w)*(1-wq), "quick": wq})
    print("Thresholds:", ths)
    return pd.DataFrame({"chat_id": test.chat_id, "target_price": predictions})

def training_scores(data):
    # Keep raw data and models in an isolated temporary directory, never in the repo.
    with tempfile.TemporaryDirectory(prefix="bargain_") as tmp:
        tmp = Path(tmp)
        for name in ("train.csv", "val.csv", "test.csv"):
            shutil.copyfile(data / name, tmp / name)
        for script in ("stack.py", "fast.py", "quick.py"):
            subprocess.run([sys.executable, str(ROOT / script)], cwd=tmp, check=True)
        scores = {}
        for key, fname in [("stack", "final_scores.npz"),
                           ("fast", "fast_scores.npz"), ("quick", "quick_scores.npz")]:
            with np.load(tmp / fname, allow_pickle=False) as z:
                for split in ["val", "test"]:
                    scores[key+"_"+split] = z[split]
        return scores

def apply_review(out, test):
    edits = json.loads((ROOT / "manual_review.json").read_text())
    for index, coord in edits.items():
        i = int(index)
        if coord is None:
            out.at[i, "target_price"] = "NONE"
        else:
            m, start, end = coord
            msg = json.loads(test.at[i,"payload"])[m]
            if msg["side"] or not 0 <= start < end <= len(msg["text"]):
                raise ValueError(f"Bad manual review coordinate: {i}")
            out.at[i,"target_price"] = msg["text"][start:end]
    print(f"Applied {len(edits)} original manual review decisions.")

def validate(out, test):
    assert list(out.columns) == ["chat_id","target_price"]
    assert out.chat_id.is_unique and list(out.chat_id) == list(test.chat_id)
    assert len(out) == len(test) and out.target_price.ne("").all()
    for i, value in enumerate(out.target_price):
        assert value == "NONE" or any(
            value in m["text"] for m in json.loads(test.at[i,"payload"]) if not m["side"])
    print(f"Verified {len(out)} rows; UTF-8 CSV; identifiers and source spans.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--mode", choices=["replay","train"], default="replay")
    parser.add_argument("--no-manual", action="store_true", help="Output automated predictions without fixed-set manual review.")
    args = parser.parse_args()
    data = args.data_dir.resolve()
    matches = all(sha(data/name) == EXPECTED[name] for name in ("train.csv","val.csv","test.csv"))
    if args.mode == "replay" and not matches:
        parser.error("Replay requires the exact original train.csv, val.csv and test.csv. For a different dataset use --mode train --no-manual.")
    train, val, test = [read(data / (name+".csv")) for name in ("train","val","test")]
    patterns = mkpatterns(train)
    val_rows, test_rows = candidate_rows(val, patterns), candidate_rows(test, patterns)
    if args.mode == "replay":
        with np.load(ROOT/"model_scores.npz",allow_pickle=False) as z:
            scores = {k:z[k] for k in z.files}
    else:
        scores = training_scores(data)
    out = combine(scores,val,test,val_rows,test_rows)
    if not args.no_manual:
        if matches:
            apply_review(out,test)
        else:
            print("Manual review skipped because the input files differ from the original dataset.")
    validate(out,test)
    out.to_csv(args.output, index=False, encoding="utf-8", lineterminator="\n")
    validate(read(args.output),test)
    if args.mode == "replay":
        expected = EXPECTED["answer.csv" if args.no_manual else "answer_v3.csv"]
        if sha(args.output) != expected:
            raise RuntimeError("The output differs from the original submission.")
        print("SHA-256 matches the historical submission exactly.")
    print("Wrote:", args.output)

if __name__ == "__main__":
    main()
