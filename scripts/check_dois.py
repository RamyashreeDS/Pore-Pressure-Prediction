"""Look up each DOI on Crossref and print the registered title, venue and year."""
import json, sys, time, urllib.request
dois = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
out = []
for doi in dois:
    try:
        req = urllib.request.Request(f"https://api.crossref.org/works/{doi}",
                                     headers={"User-Agent": "doi-check/1.0"})
        m = json.load(urllib.request.urlopen(req, timeout=20))["message"]
        title = (m.get("title") or [""])[0]
        venue = (m.get("container-title") or [""])[0]
        year = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
        auth = ", ".join(a.get("family", "") for a in m.get("author", [])[:4])
        out.append(dict(doi=doi, ok=True, year=year, authors=auth, title=title, venue=venue,
                        volume=m.get("volume"), issue=m.get("issue"), page=m.get("page") or m.get("article-number")))
    except Exception as e:
        out.append(dict(doi=doi, ok=False, error=str(e)))
    time.sleep(0.3)
for r in out:
    print(json.dumps(r, ensure_ascii=False))
