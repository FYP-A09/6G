"""Assembles supplement.tex of the submission version from the full version in ../technical.

The submission keeps the main line of the paper; everything else (all methods, all results on the twin, the negative
results) moves into its supplement. The texts are taken from ../technical/main.tex and ../technical/supplement.tex, so edit
them there and run this script again:  python papers/tnsm/assemble.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL = HERE.parent / "technical"
MAIN, SUPP = ((FULL / f).read_text(encoding="utf-8") for f in ("main.tex", "supplement.tex"))


def blocks(text, command):
    """{label or title: text} for every \\section or \\subsection of a file, headings included."""
    out = {}
    for part in re.split(rf"(?=^\\{command}{{)", text, flags=re.M)[1:]:
        part = re.split(r"^\\(?:section\*?{|bibliographystyle|begin{thebib)", part, flags=re.M)[0] if command == "subsection" else re.split(r"^\\bibliographystyle", part, flags=re.M)[0]
        head = re.match(rf"\\{command}{{(.*?)}}\n(?:\\label{{(.*?)}})?", part)
        out[head[2] or head[1]] = part.rstrip() + "\n"
    return out


def paragraph(text, start):
    """One paragraph (a line of the source) that begins with \\textbf{start}."""
    return next(line for line in text.splitlines() if line.startswith(f"\\textbf{{{start}}}")) + "\n"


sub, sec = blocks(MAIN, "subsection"), blocks(SUPP, "section")
up = lambda k: sub[k].replace("\\subsection{", "\\section{", 1)                       # a result of the paper becomes a section of the supplement
methods = "\\section{Methods in Full}\n\\label{sec:methods}\n\nThe paper describes the controllers in words. This section gives all definitions, search grids and training settings.\n\n" + "\n".join(
    sub[k] for k in ("City TGNN Forecaster", "Rule Controllers", "Learned Controllers", "Digital-Twin Gate", "Evaluation Protocol and Statistics", "Calendar and Network Sizes"))
own = "\n" + paragraph(MAIN, "It must be told the whole verdict.") + "\n" + paragraph(MAIN, "It need not explore.")
limits = "\\section{Further Limits}\n\\label{sec:limits}\n\n" + paragraph(MAIN, "Packet-level network.") + "\n" + paragraph(MAIN, "Baselines.") + "\n" + paragraph(MAIN, "Forecaster.")

ORDER = [sec["sec:mdp"], methods, up("sec:fc"), sec["sec:ablation"], sec["sec:fcdetail"], up("sec:value"), up("sec:learned"), sec["sec:margins"], sec["sec:distill"], sec["sec:explain"],
         up("sec:fcinput"), up("sec:sizes"), up("sec:city"), sec["sec:citydetail"], up("sec:gate"), up("sec:robust"), up("sec:whatif"), sec["sec:safe"], sec["sec:resplus"], up("sec:combined"),
         sec["sec:correctsup"], sec["sec:otherssup"], sec["sec:selfsup"].rstrip() + "\n" + own, sec["sec:placessup"], sec["sec:alarmsup"], sec["sec:energy"], up("sec:negative"), sec["sec:audit"], limits]
assert len(sec) == 16 and all(any(v.strip()[:60] in o for o in ORDER) for v in sec.values()), "a section of the full supplement is missing here"

intro = r"""This supplement gives the methods in full and the experiments that the paper summarises or leaves out. Sections, tables, figures and equations without the prefix ``S'' refer to the paper. Unless stated otherwise, rewards here are those of the twin's surrogate; Section~\ref{sec:packet} of the paper re-scores the main controllers at packet level.

"""
head = SUPP[SUPP.index("\\documentclass"):SUPP.index("This supplement gives")].replace("\\externaldocument{main}", "\\externaldocument[][nocite]{main}\n\\graphicspath{{../technical/}{./}}")
text = head + intro + "\n\n".join(ORDER) + "\n\n\\bibliographystyle{IEEEtran}\n\\bibliography{../technical/references}\n\n\\end{document}\n"
text = text.replace("{generated/", "{../technical/generated/").replace(" of the supplement", "").replace("which the next subsection bounds", "which Section~\\ref{sec:robust} bounds")
text = text.replace("A gated variant runs each MAPPO seed behind the approval gate of Section~\\ref{sec:methodology}", "A gated variant runs each MAPPO seed behind the approval gate of Section~\\ref{sec:methods}")
text = text.replace("The twin gate of Section~\\ref{sec:methodology}, unchanged,", "The twin gate of Section~\\ref{sec:methods}, unchanged,")
text = text.replace("The supplement gives all values (", "All values are in (").replace("All values are in (Tables~\\ref{tab:self} and~\\ref{tab:selfchange})", "Tables~\\ref{tab:self} and~\\ref{tab:selfchange} give all values")
here = set(re.findall(r"\\label{(.*?)}", text))
text = re.sub(r"(\\ref{(.*?)}) of the (?:main )?paper", lambda m: m[1] if m[2] in here else f"{m[1]} of the paper", text)
text = "% Assembled from ../technical/main.tex and ../technical/supplement.tex by assemble.py. Do not edit here.\n" + text


if __name__ == "__main__":
    (HERE / "supplement.tex").write_text(text, encoding="utf-8", newline="\n")
    print("wrote supplement.tex:", len(ORDER), "sections,", len(text.split()), "words")
