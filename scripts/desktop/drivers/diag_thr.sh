#!/usr/bin/env bash
# diag_thr.sh (D34 diagnostic, NOT a selection): byte-4x-t3l's dev F1 at
# other decision thresholds, to see whether the OPUS100/Thai recall gap is
# calibration (threshold chosen on punctuated UD dev text) or missing
# signal. Scratch output only (/home/richard/diag_thr).
set -uo pipefail
cd /home/richard/sat-cascade-src
E=results/phase1/runs/byte-4x-t3l/export
O=/home/richard/diag_thr
mkdir -p $O
LANGS="en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta"
for t in 0.05 0.1 0.2 0.3 0.4 0.55; do
  D=$O/t$t; mkdir -p $D
  ln -sf $(readlink -f $E/model.onnx) $D/model.onnx
  python3 -c "import json,sys; d=json.load(open('$E/student.json')); d['threshold']=float('$t'); json.dump(d,open('$D/student.json','w'),indent=1)"
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 nice -n 10 .venv/bin/python scripts/final_eval/run_eval.py \
    --system "bytestudent:$D" --langs $LANGS --datasets ud opus100 ersatz \
    --variants clean sacrene --split dev --evalsets-root data/sateval/devsets \
    --out-root $O/cells --threads 3 > $O/run_t$t.log 2>&1
  echo "t=$t exit $?"
done
python3 - <<'EOF'
import json, glob, os
O="/home/richard/diag_thr"
L="en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta".split()
for t in ("0.05","0.1","0.2","0.3","0.4","0.55"):
    root=glob.glob(f"{O}/cells/bytestudent:*t{t}")
    if not root: print(t,"no cells"); continue
    r=root[0]
    for var in ("clean","sacrene"):
        per=[]; byds={}
        for l in L:
            fs=[json.load(open(p))["f1"] for p in glob.glob(f"{r}/{l}/*__{var}.json")]
            for p in glob.glob(f"{r}/{l}/*__{var}.json"):
                ds=os.path.basename(p).split("__")[0]; byds.setdefault(ds,[]).append(json.load(open(p))["f1"])
            if fs: per.append(sum(fs)/len(fs))
        th=[json.load(open(p))["f1"] for p in glob.glob(f"{r}/th/opus100__{var}.json")]
        print(t, var, "macro %.2f" % (100*sum(per)/len(per)), {k: round(100*sum(v)/len(v),1) for k,v in byds.items()}, "th-opus %.1f" % (100*th[0]) if th else "")
EOF
