"""Compare C/C++/CUDA files with comments removed.

Usage: cmtcheck.py ORIG_DIR NEW_DIR FILE...   (FILE relative to both dirs)
Prints one line per file: SAME (code tokens identical) or DIFF with the first differing token.
Exit 1 if any file differs in code. Comments are replaced by a space; whitespace outside
string and character literals is normalized; literals are compared byte for byte.
"""
import re
import sys
from pathlib import Path


def tokens(src):
    out = []
    i, n = 0, len(src)
    buf = []

    def flush():
        if buf:
            out.extend("".join(buf).split())
            buf.clear()

    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
            buf.append(" ")
            continue
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            if j < 0:
                raise ValueError("unterminated comment")
            i = j + 2
            buf.append(" ")
            continue
        m = re.match(r'(?:u8|u|U|L)?R"([^()\\ ]{0,16})\(', src[i:i + 40])
        if m and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            end = ")" + m.group(1) + '"'
            j = src.find(end, i + m.end())
            if j < 0:
                raise ValueError("unterminated raw string")
            flush()
            out.append(src[i:j + len(end)])
            i = j + len(end)
            continue
        if c in "\"'":
            # a quote right after an alphanumeric that is a digit separator (C++14 1'000) is part of a number
            if c == "'" and i > 0 and src[i - 1].isalnum() and i + 1 < n and src[i + 1].isalnum() \
                    and re.match(r"[0-9a-fA-FxX']", src[i - 1]):
                buf.append(c)
                i += 1
                continue
            j = i + 1
            while j < n and src[j] != c:
                if src[j] == "\\":
                    j += 1
                elif src[j] == "\n":
                    break
                j += 1
            flush()
            out.append(src[i:j + 1])
            i = j + 1
            continue
        buf.append(c)
        i += 1
    flush()
    return out


def main():
    a, b, files = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    bad = 0
    for f in files:
        pa, pb = a / f, b / f
        if not pa.exists() and not pb.exists():
            continue
        ta = tokens(pa.read_text(errors="surrogateescape")) if pa.exists() else None
        tb = tokens(pb.read_text(errors="surrogateescape")) if pb.exists() else None
        if ta == tb:
            print(f"SAME  {f}")
            continue
        bad += 1
        if ta is None or tb is None:
            print(f"DIFF  {f}  (missing on one side)")
            continue
        k = next((k for k, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        print(f"DIFF  {f}  at token {k}: {' '.join(ta[max(0, k - 5):k + 5])!r} -> {' '.join(tb[max(0, k - 5):k + 5])!r}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
