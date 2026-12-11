import re

_NOTE = re.compile(r"^\s*(?:[-*•]|\d+[.)])?\s*NOTE\s*:\s*", re.I)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
_SRC = re.compile(r"\|\s*SRC\s*:\s*(.*)$", re.I)


def _split(body, valid_ids):
    support = []
    m = _SRC.search(body)
    if m:
        support = [int(x) for x in re.findall(r"\d+", m.group(1)) if int(x) in valid_ids]
        body = body[:m.start()]
    return dict(text=body.strip().strip("\"'").strip(), support=list(dict.fromkeys(support)))


def parse_candidates(output, valid_ids, cap=40):
    """Parse 'NOTE: text | SRC: 1,2' lines (falls back to plain bullets)."""
    cands, bullets = [], []
    for line in (output or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = _NOTE.match(line)
        if m:
            cands.append(_split(line[m.end():], valid_ids))
            continue
        b = _BULLET.match(line)
        if b:
            bullets.append(b.group(1))
    if not cands:
        cands = [_split(b, valid_ids) for b in bullets]
    seen, out = set(), []
    for c in cands:
        if len(c["text"]) >= 5 and c["text"].lower() not in seen:
            seen.add(c["text"].lower())
            out.append(c)
    return out[:cap]
