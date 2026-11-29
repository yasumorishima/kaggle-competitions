# Compile a submission directory with the official adk_submission (python3.12 venv with the wheelhouse wheels); dummy tools, one model alias.
import sys
from adk_submission.compiler import compile_submission
from adk_submission.registry import ToolRegistry, ModelRegistry
def mk(n):
    def f(**kw): return n
    f.__name__ = n; f.__doc__ = n
    return f
tools = {n: mk(n) for n in ["run_command","read_file","edit_file","write_file","get_status","submit_patch","search_similar_code","get_code_neighbors","list_files"]}
m = ModelRegistry(); m.register("gemma-4-31b-it-qat-w4a16-ct", "hosted_vllm/gemma")
for d in sys.argv[1:]:
    a = compile_submission(d, tools, m)
    print(d, type(a).__name__, [type(t).__name__ for t in a.tools], len(a.instruction))
