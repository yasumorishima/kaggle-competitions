"""Offline tests of the deliverable detection and the safety net (no model, no network, synthetic task).

Run: python3 tests/test_net.py   (needs httpx and websockets installed, like the harness)."""
import asyncio, json, os, shutil, subprocess, sys, tempfile, zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.update(MODEL_NAME="none", MODEL_BASE_URL="http://127.0.0.1:9/v1")
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import harness as h  # noqa: E402


def test_paths():
    ins = "Expected output\nOne script at output/solution.py that writes sys.argv[1] (default output/model.ifc).\n" \
          "Also write `output/notes.md`."
    got = h.deliverable_paths(ins, "/w")
    assert got == ["/w/output/notes.md", "/w/output/solution.py", "/w/output/model.ifc"], got
    assert h.deliverable_paths("see `/x/output/a.zip`.", "/w") == ["/x/output/a.zip"]


def test_expand_and_tables():
    ins = ("Write `output/submission.zip` containing, for each plant P in {NORTH, SOUTH}:\n"
           "1. `CALC_P.xlsx` with five sheets. `Point`, `Balance`\n2. `PLAN_P.dxf` on layers `A-1`, `A-2`\n"
           "3. `basis.xlsx`, with these sheets:\n\n| sheet | columns |\n|---|---|\n"
           "| `Loads` | `id`, `kw`, `pf`: one row per load |\n| `Register` | `req_id`, `doc` (number, revision), `value` |\n")
    targets = h.deliverable_paths(ins, "/w")
    members = h.package_members(ins, targets)
    shapes = h.member_shapes(ins, members)
    assert shapes["basis.xlsx"]["sheets"] == {"Loads": ["id", "kw", "pf"], "Register": ["req_id", "doc", "value"]}, shapes
    assert set(shapes["CALC_P.xlsx"]["sheets"]) == {"Point", "Balance"}, shapes
    members, shapes = h.expand_members(ins, members, shapes)
    assert members == ["CALC_NORTH.xlsx", "CALC_SOUTH.xlsx", "PLAN_NORTH.dxf", "PLAN_SOUTH.dxf", "basis.xlsx"], members
    assert shapes["PLAN_SOUTH.dxf"]["layers"] == ["A-1", "A-2"] and "CALC_P.xlsx" not in shapes
    # no range in the instruction: names stay as written
    assert h.expand_members("write `A_P.csv`", ["A_P.csv"], {}) == (["A_P.csv"], {})


class Link:
    mcp_servers = []

    def __init__(self, root, instruction):
        self.workdir, self.instruction = root, instruction

    def seconds_left(self):
        return 20000

    async def tell(self, **m):
        pass

    async def exec(self, c, t=60):
        r = subprocess.run(["bash", "-c", c], capture_output=True, text=True, cwd=self.workdir, timeout=120)
        return {"exit_code": r.returncode, "output": r.stdout + r.stderr}

    async def write(self, p, d):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(d)


async def stub_case(root):
    os.makedirs(f"{root}/output")
    open(f"{root}/output/solution.py", "w").write("raise SystemExit('stub')\n")
    ins = f"You are working in `{root}`. Replace the stub: one script at output/solution.py."
    link = Link(root, ins)
    h.SCRATCH = f"{root}/.ledger"
    h.DRAFT = f"{h.SCRATCH}/draft"
    a = h.Agent(link, h.State())

    async def probe():
        pass
    a.model.probe_context = probe
    await a.begin()
    assert a.targets == [f"{root}/output/solution.py"] and a.seeded, (a.targets, a.seeded)
    line = await a.status(0)
    assert "starting file" in line and "missing: " + a.targets[0] in line, line
    out = await a.finish({"deliverables": a.targets, "summary": "s"})
    assert "still the project's starting file" in out and not a.done, out
    await a.safety_net(final=True)  # the stub stays (it is better than a minimal file), counted as not written
    assert open(a.targets[0]).read().startswith("raise") and a.net[a.targets[0]] == (0, 1) and not a.owned
    open(a.targets[0], "w").write("print('mine')\n")
    assert not await a.unchanged_stubs()
    line = await a.status(1)
    assert "starting file" not in line and "missing: none" in line, line
    await a.model.http.aclose()


async def expand_case(root):
    os.makedirs(f"{root}/output")
    ins = (f"You are working in `{root}`. Produce `output/submission.zip` containing, for each P in {{AA, BB}}:\n"
           "1. `CALC_P.xlsx` with sheets `Point`, `Energy`\n2. `notes.md`\n")
    link = Link(root, ins)
    h.SCRATCH = f"{root}/.ledger"
    h.DRAFT = f"{h.SCRATCH}/draft"
    a = h.Agent(link, h.State())

    async def probe():
        pass
    a.model.probe_context = probe
    await a.begin()
    await a.safety_net(final=True)
    z = zipfile.ZipFile(f"{root}/output/submission.zip")
    assert sorted(z.namelist()) == ["CALC_AA.xlsx", "CALC_BB.xlsx", "notes.md"], z.namelist()
    from io import BytesIO
    try:
        import openpyxl
    except ImportError:
        return
    wb = openpyxl.load_workbook(BytesIO(z.read("CALC_BB.xlsx")))
    assert wb.sheetnames == ["Point", "Energy"], wb.sheetnames
    await a.model.http.aclose()


if __name__ == "__main__":
    test_paths()
    test_expand_and_tables()
    for case in (stub_case, expand_case):
        d = tempfile.mkdtemp()
        try:
            asyncio.run(case(d))
        finally:
            shutil.rmtree(d, ignore_errors=True)
    print("test_net ok")
