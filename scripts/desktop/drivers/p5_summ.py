"""p5_summ.py SWEEP.json [SWEEP2.json ...]: dev-only summary of threshold
sweeps on devsets2 against the tools faster than the student (point
estimates; compare.py's macro: per-language mean over datasets, then mean
over languages; each tool on its own languages)."""
import glob, json, os, sys
R = "/home/richard/sat-cascade/"
TOOLS = ["tool:punkt:pretrained:nltk-3.10.4", "tool:spacy:senter:spacy-3.8.18",
         "tool:anyseg:default:anyseg-0.5.0", "tool:razdel:default:razdel-0.5.0",
         "tool:blingfire:default:blingfire-0.1.8", "tool:segtok:default:segtok-1.5.11",
         "tool:syntok:default:syntok-1.4.4", "tool:spacy:sentencizer:spacy-3.8.18",
         "tool:spacy:xx_sent_ud:spacy-3.8.18"]


def tool_cells(sid, var):
    out = {}
    for f in glob.glob(R + f"results/punct/dev/{sid}/*/*__{var}.json"):
        lang = f.split("/")[-2]; ds = os.path.basename(f).split("__")[0]
        try:
            out[f"{lang}/{ds}"] = json.load(open(f))["f1"]
        except Exception:
            pass
    return out


def macro(cells, keys):
    per = {}
    for k in keys:
        per.setdefault(k.split("/")[0], []).append(cells[k])
    return 100 * sum(sum(v) / len(v) for v in per.values()) / len(per) if per else float("nan")


for path in sys.argv[1:]:
    sw = json.load(open(path))
    am = sw["argmax"]
    tc_, ts_ = str(am["clean"]["threshold"]), str(am["sacrene"]["threshold"])
    pcc = sw["per_cell"]["clean"][tc_]
    print(f"== {os.path.basename(path)}: clean opt {tc_} -> {100*am['clean']['macro']:.2f}; "
          f"sacrene opt {ts_} -> {100*am['sacrene']['macro']:.2f}")
    row = []
    for sid in TOOLS:
        tcl = tool_cells(sid, "clean")
        keys = [k for k in tcl if k in pcc]
        if not keys:
            continue
        d = macro(pcc, keys) - macro(tcl, keys)
        row.append(f"{sid.split(':')[1]}{'-'+sid.split(':')[2] if sid.split(':')[1]=='spacy' else ''}:{d:+.2f}({len({k.split('/')[0] for k in keys})})")
    print("   clean margin vs tools @clean-opt:", " ".join(row))
