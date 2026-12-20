"""Produce a compact English audit from replay outputs."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent

def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))

def pct(z,places=2):
    return f"{100*z['mean']:.{places}f} [{100*z['lo']:.{places}f}, {100*z['hi']:.{places}f}]"

def report():
    d=read("results.json")
    e=read("example.json")
    n=d["n"]
    assert n==480
    out=[]
    line=out.append
    line("# Held-out routing results")
    line("")
    line("We scored 15 new CLINC150 test utterances for each of 32 fixed labels. Each request gives two raw laws on the same semantic calls. R emits resource before action and A reverses these arguments. The prompt stays fixed. Each request contributes once to a given comparison. The two fixed-law counts may overlap.")
    line("")
    line("Intervals are pointwise 95% paired percentile intervals from 10,000 resamples within labels. They describe variation over requests for the given labels, checkpoint, prompt and score cache. They exclude model and numerical uncertainty. R only and A only count requests on which just the indicated tree retains the labelled call.")
    line("")
    line("## Change in the set of surviving calls")
    line("")
    line("| p | Comparison | Changed | Rate in % [95% interval] | Disjoint | Mean TV | R only | A only |")
    line("|---|---|---:|---:|---:|---:|---:|---:|")
    for key in ("0.90","0.80","0.95"):
        z=d["panels"][key]
        for name,descr in (("raw","Raw laws"),("actual","Actual serializers"),("fixed_R","Fixed R law"),("fixed_A","Fixed A law")):
            if key!="0.90" and name=="raw":continue
            r=z[name]
            line(f"| {'-' if name=='raw' else key} | {descr} | {r['changed']['sum']} | {pct(r['changed'],1)} | {r['disjoint']['sum']} | {r['tv']['mean']:.5f} | {r['gold_R_only']['sum']} | {r['gold_A_only']['sum']} |")
    z=d["panels"]["0.90"]
    joint=z["joint"]
    line("")
    line(f"At p = .90, holding a raw law fixed changes the support on {joint['changed_either']['sum']} distinct requests under at least one reference and {joint['changed_both']['sum']} under both. Gold access changes on {joint['gold_flip_either']['sum']} distinct requests. Changing the actual serializer can change the raw law itself. The actual and fixed-law rows do not decompose additively.")
    line("")
    line("## Offline comparisons at p = .90")
    line("")
    line("Every tree uses conditional probabilities derived from the indicated complete law. Only the matching token trie represents direct execution of the canonical serializer. Huffman, rank and flat require the full leaf law. Hit measures probability of drawing the labelled call. Agreement measures a match with an independent draw from the reference law.")
    line("")
    line("| Law | Tree | Mean size | Retained mass (%) | KL (nats) | Gold count | Hit (%) | Three draws (%) | Agreement (%) |")
    line("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag in ("R","A"):
        for suffix in ("Raw","R","A","Flat","Rank","Huffman"):
            a=z[tag+"_"+suffix]
            line(f"| {tag} | {suffix} | {a['size']['mean']:.3f} | {100*a['mass']['mean']:.3f} | {a['kl']['mean']:.6f} | {a['coverage']['sum']} | {100*a['hit']['mean']:.3f} | {100*a['hit3']['mean']:.3f} | {100*a['agreement']['mean']:.3f} |")
    line("")
    line("The following exploratory contrasts subtract the matching token trie or the flat tree from Huffman. All differences are in percentage points except size.")
    line("")
    line("| Law | Baseline | Size | Coverage | One draw | Three draws |")
    line("|---|---|---:|---:|---:|---:|")
    for tag in ("R","A"):
        for name in ("Local","Flat"):
            a=z[tag+"_Huffman_minus_"+name]
            line(f"| {tag} | {name} | {a['size']['mean']:.3f} | {pct(a['coverage'])} | {pct(a['hit'])} | {pct(a['hit3'])} |")
    line("")
    line("At p = .90 the one-draw change splits into gains on newly reachable gold calls and changes on calls both trees keep. Each component uses all 480 requests as denominator. The agreement guarantee concerns an independent draw from the model, so these gold-label changes are empirical.")
    line("")
    line("| Law | Huffman vs. native | Newly reached gold | Of these, certified | New component (pp) | Shared component (pp) |")
    line("|---|---|---:|---:|---:|---:|")
    for tag in ("R","A"):
        v=z[tag+"_Huffman_minus_Local"]
        line(f"| {tag} | H minus {tag} | {v['recovered']['sum']} | {v['recovered_certified']['sum']} | {100*v['hit_new']['mean']:+.4f} | {100*v['hit_shared']['mean']:+.4f} |")
    line("")
    line("## Scope of the agreement guarantee")
    line("")
    line("The sufficient condition is k + D/a <= 1/(1-p). A singleton head always meets it. The final three columns count nontrivial certified cases, native tries retaining the entire head and rank chains retaining the entire head, respectively.")
    line("")
    line("| p | Law | k = 1 | k = 32 | Certified | Certified k > 1 | Native full | Rank full |")
    line("|---|---|---:|---:|---:|---:|---:|---:|")
    for key in ("0.90","0.80","0.95"):
        for tag in ("R","A"):
            t=d["panels"][key][tag+"_head"]
            s=" | ".join(str(t[c]["sum"]) for c in ("k1","k_all","certified","certified_multi","local_full","rank_full"))
            line(f"| {key} | {tag} | {s} |")
    if e["row"] is not None:
        line("")
        line("## Worked example")
        line("")
        line(f"We chose this exploratory illustration rule during scoring. The first gold flip in frozen row order occurs at zero-based row {e['row']} under the fixed {e['reference']} law. The intent is {e['gold'][0]} and its raw probability is {e['raw_gold']:.8f}. The branch masses, including all competing calls, appear in example.json.")
        line("")
        for tag in ("R","A"):
            trace=e["by_tree"][tag]
            steps=[]
            for s in trace["branches"]:
                steps.append(f"gold group rank {s['gold_group_rank']}, kept {s['retained']} of {len(s['groups'])} groups with mass {s['retained_fraction']:.8f}")
            line(f"* {tag} tree gives probability {trace['hit']:.8f}. Successive decisions were "+" then ".join(steps)+".")
    line("")
    line("## Checks")
    line("")
    t=d["checks"]
    line(f"The {t['direct_paths']} separate forward paths produced {t['branch_scores']} branch-log-score checks, with {t['nonidentical']} nonidentical scores and maximum absolute difference {t['max_abs_logp_error']:.6f} nats. The 80-digit replay on stored scores yielded {len(t['precision_discrepancies'])} support differences over {t['support_comparisons']} comparisons. The minimum distance of a tested cumulative branch fraction from a threshold was {t['smallest_threshold_gap']:.3g}. The latter replay does not assess how changing the model batch would affect decisions.")
    line("")
    line(f"The score SHA-256 is `{d['sha256']}`.")
    return "\n".join(out)+"\n"

if __name__=="__main__":
    text=report()
    (HERE/"REPORT.md").write_text(text,encoding="utf8")
    print(text)
