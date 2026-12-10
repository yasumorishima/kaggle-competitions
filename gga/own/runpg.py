"""Run the organizer's runner on the practice ground with python -I (ours; nothing of the kit is in the repo).

    GGA_OWN_LLM=dummy:0.8 PLAYWRIGHT_BROWSERS_PATH=<PG>/kit/browsers python -I gga/own/runpg.py <PG> --games private \
        --agent gga/own/agent.py --minutes 1 --out runs/<name>

<PG> is the practice ground built by gga/practice/install.py in the scratchpad. -I keeps the script's and the
current directory off sys.path; only <PG> (the kit's gga/ package and the practice readers) is put on it.
"""
import os
import runpy
import sys

pg = os.path.abspath(sys.argv[1])
sys.path.insert(0, pg)
os.chdir(pg)
sys.argv = ["gga.runner"] + sys.argv[2:]
runpy.run_module("gga.runner", run_name="__main__", alter_sys=True)
