"""Fetch diabetic kidney disease (DKD) abstracts from PubMed via NCBI E-utilities.

Public data only. No API key needed (rate limit ~3 req/s without a key).
Output: data/corpus.jsonl — one JSON object per paper:
  {pmid, title, journal, year, abstract}

Usage:
    python3 scripts/fetch_pubmed.py [--max 3000] [--out data/corpus.jsonl]
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
QUERY = '("diabetic kidney disease"[Title/Abstract] OR "diabetic nephropathy"[Title/Abstract])'


def _get(url: str) -> bytes:
    # On institutional networks (first hit 2026-12-15 on a university
    # machine), TLS is intercepted with a locally installed root CA:
    # browsers and curl trust it via the OS keychain, but Python's
    # urllib does not, and verification fails with "self-signed
    # certificate in certificate chain". truststore makes Python use
    # the OS trust store. Optional dependency: without it, behavior
    # is unchanged. Never disable verification instead.
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    req = urllib.request.Request(url, headers={"User-Agent": "dkd-rag/0.1 (research project)"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def esearch(query: str, retmax: int) -> list[str]:
    params = urllib.parse.urlencode(
        {"db": "pubmed", "term": query, "retmax": retmax, "retmode": "json", "sort": "pub_date"}
    )
    data = json.loads(_get(f"{EUTILS}/esearch.fcgi?{params}"))
    return data["esearchresult"]["idlist"]


def efetch_batch(pmids: list[str]) -> list[dict]:
    params = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})
    root = ET.fromstring(_get(f"{EUTILS}/efetch.fcgi?{params}"))
    papers = []
    for article in root.iter("PubmedArticle"):
        pmid_el = article.find(".//MedlineCitation/PMID")
        title_el = article.find(".//Article/ArticleTitle")
        if pmid_el is None or title_el is None:
            continue
        # Structured abstracts have multiple AbstractText elements with Label attrs.
        parts = []
        for at in article.findall(".//Abstract/AbstractText"):
            text = "".join(at.itertext()).strip()
            if not text:
                continue
            label = at.get("Label")
            parts.append(f"{label}: {text}" if label else text)
        abstract = "\n".join(parts).strip()
        if not abstract:
            continue  # RAG corpus needs the abstract text; skip title-only records
        year_el = article.find(".//JournalIssue/PubDate/Year")
        if year_el is None:
            year_el = article.find(".//JournalIssue/PubDate/MedlineDate")
        journal_el = article.find(".//Journal/Title")
        papers.append(
            {
                "pmid": pmid_el.text,
                "title": "".join(title_el.itertext()).strip(),
                "journal": journal_el.text if journal_el is not None else "",
                "year": (year_el.text or "")[:4] if year_el is not None else "",
                "abstract": abstract,
            }
        )
    return papers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=3000, help="max papers to fetch")
    ap.add_argument("--out", default="data/corpus.jsonl")
    ap.add_argument("--batch", type=int, default=200)
    args = ap.parse_args()

    pmids = esearch(QUERY, args.max)
    print(f"esearch returned {len(pmids)} PMIDs; fetching abstracts...")
    papers: list[dict] = []
    for i in range(0, len(pmids), args.batch):
        batch = pmids[i : i + args.batch]
        got = efetch_batch(batch)
        papers.extend(got)
        print(f"  batch {i // args.batch + 1}: +{len(got)} with abstracts (total {len(papers)})")
        time.sleep(0.4)  # stay under the no-key rate limit

    with open(args.out, "w", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"wrote {len(papers)} papers -> {args.out}")


if __name__ == "__main__":
    main()
