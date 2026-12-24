"""Test tablolarını kayıtlı sonuçlardan yeniler ve raporu PDF yapar (Chrome veya Edge gerekir).

report/student_number.txt varsa (repoya girmez) numaralı teslim kopyasını da teslim/ klasörüne yazar.
Kullanım: python scripts/17_build_report.py
"""

import json
import re
import subprocess
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
NAME = "ARI_YZM5110_Practical"
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
CSS = """
@page { size: A4; margin: 20mm 19mm 18mm; @bottom-center { content: counter(page) " / " counter(pages); font: 8.5pt Calibri; color: #5F6B6F; } }
body { font: 10.5pt/1.45 Calibri, sans-serif; color: #191919; }
h1 { font: bold 21pt/1.2 Cambria, serif; color: #0F3C48; margin: 0 0 12pt; }
h2 { font: bold 14.5pt/1.25 Cambria, serif; color: #0F3C48; margin: 20pt 0 6pt; break-after: avoid; }
h3 { font: bold 11.5pt/1.3 Cambria, serif; color: #007C99; margin: 14pt 0 5pt; break-after: avoid; }
p, ul, ol { margin: 0 0 7pt; } ul, ol { padding-left: 16pt; } li { margin-bottom: 2.5pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 11pt; font-size: 9pt; line-height: 1.3; }
table, figure { break-inside: avoid; } thead { display: table-header-group; }
th { text-align: left; border-bottom: 1.2pt solid #0F3C48; padding: 3pt 5pt; }
td { border-bottom: .5pt solid #D5DCDE; padding: 3pt 5pt; vertical-align: top; }
code { font: 9pt Consolas, monospace; } a { color: #00627A; text-decoration: none; overflow-wrap: anywhere; }
blockquote { margin: 8pt 0; padding: 7pt 10pt; background: #F1F5F6; } blockquote p { margin: 0; }
figure { margin: 8pt 0 12pt; } figure img { width: 100%; } figcaption { font-size: 9pt; color: #5F6B6F; }
"""


def tables() -> dict:
    test = json.loads((ROOT / "results" / "test_results.json").read_text(encoding="utf-8"))
    models, methods, stress = test["models"], test["deferral"]["methods"], test["stress"]["conditions"]

    rows = ["| Classifier | Accuracy | Macro-F1 | Error at 20% budget (confidence) |", "|---|---:|---:|---:|"]
    for key, name in (("majority", "Majority"), ("mlp_text", "Text only (MLP)"), ("mlp_image", "Image only (MLP)"),
                      ("independent_product", "Independent product"), ("lr_joint", "Joint logistic regression"),
                      ("mlp_joint", "Joint MLP"), ("final_base", "**Final classifier**")):
        v = models[key]
        error = f"{methods['D1']['selective_error']['0.2']:.3f} (D1)" if key == "final_base" else f"{v['selective_error_by_budget']['20']['mean']:.3f}"
        rows.append(f"| {name} | {v['accuracy']['mean']:.3f} | {v['macro_f1']['mean']:.3f} | {error} |")
    out = {"classifiers": rows}

    rows = ["| Deferral method | Error at 10% | Error at 20% | Error at 30% | AURC |", "|---|---:|---:|---:|---:|"]
    for key, name in (("D0", "D0 Random"), ("D1", "D1 Lowest confidence"), ("D2", "D2 Entropy"), ("D3", "D3 Disagreement only"),
                      ("D4", "D4 Learned, confidence only"), ("D5", "**D5 Learned, confidence + relation**"),
                      ("D6_only_R_states", "Confidence + state probabilities"), ("D7", "D7 Perfect ordering")):
        v = methods[key]
        rows.append(f"| {name} | " + " | ".join(f"{v['selective_error'][b]:.3f}" for b in ("0.1", "0.2", "0.3")) + f" | {v['aurc']:.3f} |")
    out["deferral"] = rows

    rows = ["| Test condition (1,000 posts, D5, fixed development threshold) | Deferred | Error of automatic decisions |", "|---|---:|---:|"]
    for key, name in (("clean", "Clean"), ("jpeg_3", "Strongest JPEG compression"), ("lowres_3", "Strongest low resolution"),
                      ("blur_3", "Strongest blur"), ("truncate_50", "Half of the text"), ("truncate_25", "Quarter of the text"),
                      ("swap_same_event", "Wrong image, same disaster"), ("swap_other_event", "Wrong image, other disaster")):
        v = stress[key]["D5"]
        rows.append(f"| {name} | {100 * v['deferral_rate_fixed_threshold']:.1f}% | {100 * v['automatic_error_fixed_threshold']:.1f}% |")
    out["stress"] = rows
    return out


def pdf(markdown: str, target: Path) -> None:
    html = MarkdownIt("commonmark", {"html": True}).enable("table").render(markdown)
    html = html.replace("<thead>\n<tr>\n<th></th>\n<th></th>\n</tr>\n</thead>", "")
    html = re.sub(r'<p><img src="([^"]+)" alt="([^"]*)" ?/?></p>', r'<figure><img src="\1" alt="\2"><figcaption>\2</figcaption></figure>', html)
    html = re.sub(r'(?<!["=>])(https://[^\s<)]+)(?![^<]*</a>)', r'<a href="\1">\1</a>', html)
    page = f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{NAME}</title><base href="{REPORT.as_uri()}/"><style>{CSS}</style></head><body>{html}</body></html>'
    browser = next(b for b in BROWSERS if Path(b).exists())
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        source = Path(folder) / "report.html"
        source.write_text(page, encoding="utf-8")
        output = Path(folder) / "report.pdf"
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--allow-file-access-from-files", f"--user-data-dir={folder}/profile",
                        "--no-pdf-header-footer", f"--print-to-pdf={output}", source.as_uri()], check=True, capture_output=True, timeout=90)
        target.write_bytes(output.read_bytes())


def main() -> None:
    source = REPORT / f"{NAME}.md"
    text = source.read_text(encoding="utf-8")
    for name, rows in tables().items():
        text, count = re.subn(rf"(<!-- table:{name} -->\n).*?(\n<!-- /table -->)", lambda m: m[1] + "\n".join(rows) + m[2], text, flags=re.S)
        assert count == 1, name
    source.write_text(text, encoding="utf-8", newline="\n")
    # HTML yorumları tabloyu paragraf saymasın diye çevresine boş satır konur.
    text = re.sub(r"<!-- /?table[^>]*-->", "", text)
    pdf(text, REPORT / f"{NAME}.pdf")
    number = REPORT / "student_number.txt"
    if number.exists():
        row = "| **Student** | Abdullah Musab ARI |\n"
        assert text.count(row) == 1
        pdf(text.replace(row, f"{row}| **Student number** | {number.read_text().strip()} |\n"), ROOT / "teslim" / f"{NAME}.pdf")
    print("tamamlandı")


if __name__ == "__main__":
    main()
