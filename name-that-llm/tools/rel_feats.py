# Prompt-relative stylometric features (#26, part "rel"): 64 dense style features of a passage, and centring inside a
# (recovered) prompt group. Shared by tools/rel_sim.py and the ntl0-rel kernel (kernels/ntl0/build.py inlines this file).
import re, numpy as np
REL_MARK = ["—", "–", "-", ";", ":", ",", ".", "!", "?", "(", "\"", "'", "“", "’", "*", "…", "%", "/"]
REL_FUNC = ["the", "and", "of", "to", "a", "in", "is", "that", "it", "this", "as", "for", "with", "but", "not", "or", "can", "be",
            "which", "while", "rather", "than", "often", "may", "might", "also", "such", "these", "its", "their", "more", "when"]
_WR = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?"); _SR = re.compile(r"[^.!?]+[.!?]+")
def dense(texts):
    rows = []
    for t in texts:
        t = t if isinstance(t, str) else str(t)
        tok = _WR.findall(t); n = max(1, len(tok)); ch = max(1, len(t)); low = [w.lower() for w in tok]
        sl = np.array([len(_WR.findall(s)) for s in _SR.findall(t)] or [n], float); wl = np.array([len(w) for w in tok] or [0], float)
        rows.append(np.r_[np.log1p(n), np.log1p(ch), len(sl), sl.mean(), sl.std(), sl.max(), wl.mean(), wl.std(), len(set(low)) / n,
                          sum(c.isupper() for c in t) / ch, sum(c.isdigit() for c in t) / ch, sum(ord(c) > 127 for c in t) / ch,
                          np.mean([w[0].isupper() for w in tok]) if tok else 0, t.strip()[-1:] in ".!?",
                          [t.count(m) / n for m in REL_MARK], [low.count(w) / n for w in REL_FUNC]])
    return np.asarray(rows, float)
def centre(D, g):
    """D minus the mean of its group (a singleton group becomes 0)."""
    u, inv = np.unique(np.asarray(g), return_inverse=True); M = np.zeros((len(u), D.shape[1])); np.add.at(M, inv, D)
    return D - (M / np.bincount(inv)[:, None])[inv]
