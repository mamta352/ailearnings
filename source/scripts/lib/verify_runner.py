"""Run the Python code blocks of one post in order, in a shared namespace.

Input (stdin, JSON): {"slug", "blocks": [{"line", "code", "skip"}], "stub": path|null, "timeout": seconds (optional),
                      "stub_dir": path, "posts": {slug: [blocks...]}}
Output (stdout, JSON): per-block results and the packages the executed code imported.
Each block gets a time limit. Blocks marked no-run are reported, not executed.
"""
import ast, contextlib, io, json, os, signal, sys, tempfile, traceback, warnings
from importlib import metadata

TIMEOUT_SECONDS = 60
warnings.filterwarnings("ignore")


class BlockTimeout(Exception):
    pass


timeout_seconds = TIMEOUT_SECONDS


def _alarm(_signum, _frame):
    raise BlockTimeout(f"block exceeded {timeout_seconds}s")


def top_level_imports(code):
    names = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def package_versions(modules):
    dist_map = metadata.packages_distributions()
    out = {}
    for mod in sorted(modules):
        for dist in dist_map.get(mod, []):
            try:
                out[dist] = metadata.version(dist)
            except metadata.PackageNotFoundError:
                pass
    return out


_depth = 0


def run_block(code, namespace, label):
    global _depth
    outermost = _depth == 0
    if outermost:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(timeout_seconds)
    _depth += 1
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(code, label, "exec"), namespace)
        return None
    except BaseException as exc:
        tb = traceback.format_exception_only(type(exc), exc)[-1].strip()
        return tb
    finally:
        _depth -= 1
        if outermost:
            signal.alarm(0)


def main():
    global timeout_seconds
    req = json.load(sys.stdin)
    timeout_seconds = int(req.get("timeout") or TIMEOUT_SECONDS)
    workdir = tempfile.mkdtemp(prefix="verify-")
    os.chdir(workdir)
    namespace = {"__name__": "post"}

    def prelude(slug, count=None):
        blocks = [b for b in req["posts"][slug] if not b["skip"]]
        for b in blocks[:count]:
            err = run_block(b["code"], namespace, f"{slug}:{b['line']}")
            if err:
                raise RuntimeError(f"prelude {slug} line {b['line']}: {err}")

    namespace["prelude"] = prelude
    namespace["workdir"] = workdir
    namespace["stubs_dir"] = os.path.dirname(req["stub"]) if req.get("stub") else None

    if req.get("stub"):
        err = run_block(open(req["stub"]).read(), namespace, req["stub"])
        if err:
            print(json.dumps({"fatal": f"stub failed: {err}"}))
            sys.exit(0)

    results, imported = [], set()
    for b in req["blocks"]:
        if b["skip"]:
            results.append({"line": b["line"], "status": "skipped", "reason": b["skip"]})
            continue
        err = run_block(b["code"], namespace, f"{req['slug']}:{b['line']}")
        if err:
            results.append({"line": b["line"], "status": "failed", "error": err})
        else:
            results.append({"line": b["line"], "status": "executed"})
            imported |= top_level_imports(b["code"])

    print(json.dumps({
        "python": ".".join(map(str, sys.version_info[:3])),
        "packages": package_versions(imported),
        "results": results,
    }))


main()
