"""Append BibTeX entries built from Crossref records (nothing typed by hand)."""
import json, sys, time, urllib.parse, urllib.request
from pathlib import Path

ENTRIES = {
    "keshavarzi2013": "10.1080/19648189.2013.811614", "farsi2021": "10.1007/s11053-021-09852-2",
    "zhang2022": "10.1016/j.egyr.2022.01.012", "jafarizadeh2022": "10.1016/j.egyr.2022.04.073",
    "yalamanchi2025": "10.1007/s11600-025-01530-8", "naeini2019": "10.15530/urtec-2019-111",
    "zhangx2024": "10.1016/j.petsci.2023.11.006", "wadoux2021": "10.1016/j.ecolmodel.2021.109692",
    "lerest2014": "10.1111/geb.12161", "hall2017": "10.1190/tle36030267.1",
    "liu2020": "10.3390/s20133643", "xu2024": "10.1016/j.aiig.2024.100091",
    "kaufman2012": "10.1145/2382577.2382579", "karpatne2017": "10.1109/tkde.2017.2720168",
    "reichstein2019": "10.1038/s41586-019-0912-1", "bergen2019": "10.1126/science.aau0323",
    "zhangt2023": "10.3389/feart.2023.1217384", "zhangj2025": "10.3390/s25030836",
}
bib = Path(sys.argv[1])
text = bib.read_text()
out = []
for key, doi in ENTRIES.items():
    if f"{{{key}," in text:
        continue
    for attempt in range(4):
        try:
            m = json.load(urllib.request.urlopen(urllib.request.Request(
                "https://api.crossref.org/works/" + urllib.parse.quote(doi), headers={"User-Agent": "bib/1.0"}), timeout=40))["message"]
            break
        except Exception:
            time.sleep(5)
    au = " and ".join((f"{a.get('family','')}, {a.get('given','')}" if a.get("given") else a.get("family", a.get("name", "")))
                      for a in m.get("author", [])).replace("‐", "-")
    kind = "inproceedings" if m.get("type") in ("proceedings-article",) else "article"
    venue = (m.get("container-title") or [""])[0]
    f = {"author": au, "title": (m.get("title") or [""])[0], ("booktitle" if kind == "inproceedings" else "journal"): venue,
         "volume": m.get("volume"), "number": m.get("issue"), "pages": (m.get("page") or m.get("article-number") or "").replace("-", "--"),
         "year": (m.get("issued", {}).get("date-parts") or [[None]])[0][0], "doi": doi}
    body = ",\n".join(f"  {k:7} = {{{v}}}" for k, v in f.items() if v)
    out.append(f"\n% Checked against Crossref (DOI {doi}).\n@{kind}{{{key},\n{body}\n}}\n")
    print("added", key, "|", f["title"][:70])
    time.sleep(1.0)
bib.write_text(text + "".join(out))
