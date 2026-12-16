"""Replace table blocks (by label) in a thesis chapter with the regenerated ones.  python sync_tables.py chapter.tex tables.tex"""
import re, sys
ch, tb = sys.argv[1], sys.argv[2]
s = open(ch, encoding="utf-8").read(); T = open(tb, encoding="utf-8").read()
pat = r"\\begin\{table\}(?:(?!\\end\{table\}).)*?\\label\{%s\}.*?\\end\{table\}\n"
for m in re.finditer(r"\\label\{(tab:[a-z0-9]+)\}", T):
    lab = m.group(1); new = re.search(pat % lab, T, re.S).group(0)
    old = re.search(pat % lab, s, re.S)
    if old:
        s = s[:old.start()] + new + s[old.end():]; print("replaced", lab)
open(ch, "w", encoding="utf-8").write(s)
