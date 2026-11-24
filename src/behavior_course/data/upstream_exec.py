"""Helpers to execute ORIGINAL upstream function source (pinned) without importing its heavy deps."""
import ast
import textwrap


def function_source(path, name, cls=None):
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if cls:
        nodes = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body
    fn = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    return textwrap.dedent(ast.get_source_segment(path.read_text(), fn))


def load_function(path, name, cls=None, **namespace):
    ns = dict(namespace)
    exec(compile(function_source(path, name, cls), str(path), "exec"), ns)
    return ns[name]
