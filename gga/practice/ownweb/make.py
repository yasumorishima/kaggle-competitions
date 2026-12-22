"""Write our eight own games (games.js) as web folders plus their practice-ground config.

    python -I gga/practice/ownweb/make.py OUT_DIR      -> OUT_DIR/<slug>/index.html, OUT_DIR/games.json

The config is the input of gga/practice/install.py (--config). References are our estimate of a decent human's
10 minutes (provisional); they only scale the score, paired comparisons do not depend on them.
"""
import json
import sys
from pathlib import Path

ROWS = {  # key: title, genre, description, controls, reference
    "stars": ("Star Field", "Action", "Collect stars and avoid the red balls. Score is the number of stars collected.",
              "Press Space to start. Use the arrow keys or WASD to move.", 150),
    "hopper": ("Coin Hopper", "Platformer", "Jump between platforms and collect the coin. Score is the number of coins.",
               "Press Enter to start. Left and Right move, Up or Space jumps.", 120),
    "gaps": ("Gap Flyer", "Arcade", "Fly through the gaps between the pillars. Score is the number of pillars passed.",
             "Click to start. Click or press Space to flap upwards.", 40),
    "bricks": ("Brick Wall", "Arcade", "Bounce the ball off the paddle to break the bricks. Score is bricks broken.",
               "Press Space to start. Left and Right move the paddle.", 100),
    "slide": ("Double Up", "Puzzle", "Slide the tiles; equal tiles merge. Score is the sum of the merged tiles.",
              "Press Enter to start. The arrow keys slide all tiles.", 4000),
    "maze": ("Maze Runner", "Puzzle", "Reach the green exit of each maze. Score is the number of exits reached.",
             "Press Space to start. Each arrow key press moves one tile.", 40),
    "odd": ("Odd One Out", "Puzzle", "Click the tile whose colour differs. Three wrong clicks end the game.",
            "Click START, then click tiles with the left mouse button.", 60),
    "mine": ("Ore Clicker", "Idle", "Mine ore by clicking it and buy upgrades with the gold. Score is all gold mined.",
             "Click START, then click the ore and the upgrade buttons with the left mouse button.", 8000),
}


def make(out):
    here, out = Path(__file__).resolve().parent, Path(out)
    js, games = (here / "games.js").read_text(), {}
    for k, (title, genre, desc, ctl, ref) in ROWS.items():
        d = out / f"own-{k}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(f"<!doctype html><meta charset=utf-8><title>{title}</title><body><script>"
                                      f"const GAME={k!r};\n{js}</script></body>")
        games["own_" + k] = {"slug": f"own-{k}", "title": title, "genre": genre, "description": desc, "controls": ctl,
                             "reader": {"pattern": r"SCORE (\d+)", "source": "canvas", "flags": ""},
                             "scoring": {"metric": "score", "direction": "maximize", "reference": ref,
                                         "provisional": True}, "source": "own (yasunorim)"}
    (out / "games.json").write_text(json.dumps({"games": games}, indent=1))
    return games


if __name__ == "__main__":
    print(sorted(make(sys.argv[1])))
