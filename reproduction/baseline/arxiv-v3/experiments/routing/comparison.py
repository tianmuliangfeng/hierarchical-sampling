"""Compare the two checkpoints on identical prompts, with no pooling or inference."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def main():
    small=read(HERE/"sensitivity/scores.json")
    other=read(HERE/"pilot/results.json")
    x=read(HERE/"sensitivity/results.json")
    assert other["sha256"]==small["meta"]["original_scores"]
    assert other["n"]==x["n"]==64 and len(small["checks"])==18
    output=[
        "# Exploratory checkpoint comparison",
        "",
        "Both checkpoints score the 64 original CLINC routing prompts with the same finite grammar. Entries count requests with different surviving call sets at p = .90. Each fixed-law column changes only the grouping. Parentheses give mean total variation on all 64 requests. The two fixed-law columns overlap.",
        "",
        "| Qwen2.5 Instruct Q8_0 | Actual serializers | Fixed R law | Fixed A law |",
        "|---|---:|---:|---:|",
    ]
    for name,ref in [("1.5B",other),("0.5B",x)]:
        panel=ref["panels"]["0.90"]
        row=[f"{panel[k]['changed']['sum']} ({panel[k]['tv']['mean']:.4f})"
             for k in ["actual","fixed_R","fixed_A"]]
        output.append("| "+name+" | "+" | ".join(row)+" |")
    t=x["checks"]
    output.extend(["","The checkpoints share a model family and the original examples. This comparison is separate from the 480-request holdout. It cannot establish how the effect scales with model size.",
        "",f"The smaller checkpoint used two CPU threads. The {t['direct_paths']} direct paths produced {t['branch_scores']} branch-score comparisons, of which {t['nonidentical']} differed. The maximum absolute difference was {t['max_abs_logp_error']:.6f} nats. Replaying the stored scores at 80 decimal digits yielded {len(t['precision_discrepancies'])} different supports in {t['support_comparisons']} checks.",
        "",f"[Checkpoint source]({small['meta']['url']}). GGUF SHA-256 `{small['meta']['gguf']}`.",
        ""])
    text="\n".join(output)
    (HERE/"sensitivity/REPORT.md").write_text(text,encoding="utf8")
    print(text)

if __name__=="__main__":main()
