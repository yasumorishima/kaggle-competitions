"""Paired validation of b5r (never a submission): writes b5r_val.py = kernels/b5r/main.py patched exactly like
kernels/b5x/build_val.py patches b5x (same fake test: 400 e180-not-in-train + 250 np-examples stripped, same ids),
so its b5x_val_ranks.csv pairs molecule by molecule with b5x's run.

    python enveda-casmi26/kernels/b5r/build_val.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(HERE, "..", "b5x", "build_val.py"), encoding="utf-8").read()
code = code.replace('open(os.path.join(HERE, "b5x_val.py"), "w"', 'open(os.path.join(HERE, "b5r_val.py"), "w"')
code = code.replace('print("wrote", os.path.join(HERE, "b5x_val.py")', 'print("wrote", os.path.join(HERE, "b5r_val.py")')
code = code.replace("rep('\"\"\"CASMI26 B5X', '\"\"\"VALIDATION (b5x/build_val.py, never a submission). CASMI26 B5X')",
                    "rep('\"\"\"CASMI26 B5R', '\"\"\"VALIDATION (b5r/build_val.py, never a submission). CASMI26 B5R')")
exec(compile(code, "b5x_build_val", "exec"), {"__file__": os.path.join(HERE, "build_val.py"), "__name__": "__main__"})
