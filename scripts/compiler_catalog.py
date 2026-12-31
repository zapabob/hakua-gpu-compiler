"""Extract a factual inventory from the pinned Microsoft and NVIDIA page set."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import re
from urllib.request import urlopen

SOURCES = {
    "cl": "https://learn.microsoft.com/en-us/cpp/build/reference/compiler-options-listed-alphabetically?view=msvc-170",
    "cpp": "https://learn.microsoft.com/en-us/cpp/overview/visual-cpp-language-conformance?view=msvc-170",
    "std": "https://learn.microsoft.com/en-us/cpp/standard-library/cpp-standard-library-header-files?view=msvc-170",
    "abi": "https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention?view=msvc-170",
    "c": "https://learn.microsoft.com/en-us/cpp/c-language/c-keywords?view=msvc-170",
    "kw": "https://learn.microsoft.com/en-us/cpp/cpp/keywords-cpp?view=msvc-170",
    "nvcc": "https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/",
    "ptx": "https://docs.nvidia.com/cuda/parallel-thread-execution/",
    "cuda": "https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html",
    "math": "https://docs.nvidia.com/cuda/cuda-math-api/",
    "ext": "https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html",
    "macros": "https://learn.microsoft.com/en-us/cpp/preprocessor/predefined-macros?view=msvc-170",
    "intrin": "https://learn.microsoft.com/en-us/cpp/intrinsics/x64-amd64-intrinsics-list?view=msvc-170",
    "fp": "https://learn.microsoft.com/en-us/cpp/build/reference/fp-specify-floating-point-behavior?view=msvc-170",
    "coff": "https://learn.microsoft.com/en-us/windows/win32/debug/pe-format"
}


def plain(markup):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", markup)).split())


def tables(page):
    for table in re.findall(r"<table\b.*?</table>", page, re.S):
        yield [[plain(cell) for cell in re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.S)]
               for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", table, re.S)]


def extract(key, page):
    data = list(tables(page))
    if key in ("cl", "intrin", "fp"):
        for row in data[0]:
            if row:
                yield key, row[0], row[1] if key == "intrin" else ""
    elif key in ("kw", "c", "macros"):
        body = page.split('<div class="content">')[-1].split('<h2 id="see-also"')[0]
        pieces = re.split(r'<h2 id="([^"]+)"', body)
        for section, block in zip(pieces[1::2], pieces[2::2]):
            if key == "macros":
                block = "".join(re.findall(r"<li>\s*<p>(.*?</code>)", block, re.S))
            for item in re.findall(r"<code>(.*?)</code>", block, re.S):
                name = plain(item)
                if re.fullmatch(r"[a-zA-Z_][\w ]*", name):
                    yield key, name, section
    elif key == "std":
        for table in data:
            for row in table:
                for name in re.findall(r"<([\w.]+)>", " ".join(row)):
                    yield "header", name, ""
    elif key == "cpp":
        for group, table in zip(("cpp-core", "c-core", "cpp-lib", "c-lib"), data):
            for i, row in enumerate(table, 1):
                if len(row) < 2 or re.match(r"^C(?:\+\+)?\d+.*features", row[0]):
                    continue
                papers = re.findall(r"\b[NP]\d{4}(?:R\d+)?\b", row[0], re.I)
                yield group, ",".join(papers) or f"row-{i}", f"{i} | {row[1]}"
    elif key == "cuda":
        for version, table in zip((11, 14, 17, 20, 23), data):
            for i, row in enumerate(table, 1):
                if len(row) >= 3:
                    yield f"cuda-cpp{version}", row[1] or f"row-{i}", f"{i} | {row[2]}"
    elif key == "nvcc":
        for heading in re.findall(r"<h[1-6]\b[^>]*>(.*?)</h[1-6]>", page, re.S):
            title = plain(heading)
            name = re.match(r"(4\.2\.[\d.]+)\s+(--[\w-]+)", title)
            if name:
                short = re.search(r"\((-[\w-]+)\)", title)
                yield "nvcc", name[2], name[1] + (" "+short[1] if short else "")
        for row in data[0]:
            if row:
                yield "suffix", row[0], ""
    elif key == "ptx":
        for category, table in zip(("directive", "instruction", "register"), data):
            for row in table:
                for name in row:
                    if name:
                        yield category, name, ""
    elif key == "math":
        for path in re.findall(r'href="cuda_math_api/([^"]+)\.html"', page):
            yield "math-group", path, ""
    elif key == "ext":
        for section in re.findall(r'<section id="([^"]+)"', page):
            yield "extension", section, ""
    elif key == "abi":
        for row in data[0]:
            if row:
                yield "win64", row[0], " | ".join(reversed(row[1:]))
    elif key == "coff":
        for name in re.findall(r"\bIMAGE_(?:REL_AMD64|FILE_MACHINE|SCN|SYM_CLASS)_[A-Z0-9_]+\b", plain(page)):
            yield "coff", name, ""


def search(cache, output, query):
    """Resolve feature names locally, refusing stale table offsets."""
    manifest = json.loads((output/"sources.json").read_text(encoding="utf8"))
    groups = {"cpp": ("cpp-core", "c-core", "cpp-lib", "c-lib"),
              "cuda": tuple(f"cuda-cpp{i}" for i in (11, 14, 17, 20, 23))}
    lookup = {}
    for key, categories in groups.items():
        raw = (cache/(key+".html")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest[key]["sha256"]:
            raise ValueError(f"{key} page changed, regenerate into a separate directory")
        # CUDA also embeds one-row layout tables after the feature matrices.
        matrices = [t for t in tables(raw.decode("utf8")) if len(t) > 1]
        lookup.update(zip(categories, matrices, strict=True))
    with (output/"inventory.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            group = row["category"]
            label = ""
            if group in lookup:
                number = int(row["reference_context"].split(" | ")[0])
                label = lookup[group][number-1][0]
            line = " ".join((row["id"], row["identifier"], label, row["reference_context"]))
            if query.casefold() in line.casefold():
                print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch-missing", action="store_true")
    parser.add_argument("--find", help="search existing inventory and cached feature names")
    args = parser.parse_args()
    if args.find:
        search(args.cache, args.output, args.find)
        return
    args.cache.mkdir(exist_ok=True, parents=True)
    entries, sources = [], {}
    for key, url in SOURCES.items():
        path = args.cache / (key+".html")
        if not path.exists() and args.fetch_missing:
            with urlopen(url, timeout=60) as response:
                raw = response.read()
            raw.decode("utf8")
            path.write_bytes(raw)
        raw = path.read_bytes()
        items = sorted(set(extract(key, raw.decode("utf8"))))
        if not items:
            raise ValueError(f"No data for {key}, check documentation layout")
        sources[key] = dict(url=url, sha256=hashlib.sha256(raw).hexdigest(), count=len(items))
        for group, item, context in items:
            fingerprint = json.dumps([key, group, item, context]).encode()
            uid = group+"-"+hashlib.sha256(fingerprint).hexdigest()[:12]
            entries.append([uid, key, group, item, context, "untested"])
    assert len(set(r[0] for r in entries)) == len(entries)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"sources.json").write_text(json.dumps(sources, indent=2)+"\n", encoding="utf8")
    with (args.output/"inventory.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["id", "source", "category", "identifier", "reference_context", "gpucc"])
        writer.writerows(entries)
    print(len(entries), {k:v["count"] for k,v in sources.items()})


if __name__ == "__main__":
    main()
