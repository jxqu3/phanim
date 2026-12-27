"""Finds the first statement of ``construct()`` which an edit can affect.

A reload may reuse what was recorded before that statement, see ``fast_forward.py``. The
old and the new code are compared as syntax trees. A changed function, class or constant
affects every statement which can reach its name. Names are matched by themselves, whatever
they belong to, so this errs on the side of running too much.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from functools import lru_cache
import inspect
import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import CodeType

    # The source of each user module by its path
    Sources = dict[str, str]

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
# What these reach cannot be told from the names in the code
_COMPUTED_ACCESS = {"eval", "exec", "globals", "vars", "__import__"}
_COMPUTED_ATTRIBUTES = {"__dict__", "__subclasses__", "import_module", "__globals__"}
_NAMED_ACCESS = {"getattr", "setattr", "delattr"}


@dataclass
class CodeChanges:
    """Which statements of ``construct()`` do the same as before."""

    # The first and last line of every top-level statement, and its content
    statements: list[tuple[int, int, str]] = field(default_factory=list)
    # The first one which may do something else. There may be none.
    first_affected: int = 0
    # Why that one is, or why the scene has to run in full
    reason: str = ""
    code: CodeType | None = None

    @property
    def line(self) -> int | None:
        if self.code is not None and self.first_affected < len(self.statements):
            return self.statements[self.first_affected][0]
        return None

    def index_of(self, line: int) -> int | None:
        # The last one, as several statements may share a line
        for index, (first, last, _) in reversed(list(enumerate(self.statements))):
            if first <= line <= last:
                return index
        return None


class _RunInFull(Exception):
    pass


@dataclass(frozen=True)
class _Part:
    """A piece of code: its content, the names in it, and why these may not be all."""

    content: str
    names: frozenset[str]
    doubt: str | None


@lru_cache(maxsize=4096)
def _module_of(name: str) -> str:
    """Whether importing a module inside of a function may bring in changed code."""
    from phanimlib.module_loader import ModuleLoader

    module = sys.modules.get(name)
    if module is None:
        return "unknown"
    user = ModuleLoader._is_user_defined_module(name) and ModuleLoader._is_reloadable(module)
    return "user" if user else "library"


def _part(*nodes: ast.AST, in_function: bool = True) -> _Part:
    names = set()
    doubt = None

    def doubtful(what: str, node: ast.AST) -> None:
        nonlocal doubt
        doubt = doubt or f"{what} (line {node.lineno})"

    for root in nodes:
        for node in ast.walk(root):
            if isinstance(node, ast.Name):
                names.add(node.id)
                if node.id in _COMPUTED_ACCESS:
                    doubtful(node.id, node)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
                if node.attr in _COMPUTED_ATTRIBUTES:
                    doubtful(node.attr, node)
            elif isinstance(node, ast.Constant):
                # Such as the name given to getattr
                if isinstance(node.value, str) and node.value.isidentifier():
                    names.add(node.value)
            elif isinstance(node, ast.Call):
                called = node.func.id if isinstance(node.func, ast.Name) else None
                if called in _NAMED_ACCESS and not (
                    len(node.args) > 1 and isinstance(node.args[1], ast.Constant)
                ):
                    doubtful(f"{called} with a computed name", node)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    names.update((alias.name.split(".")[-1], alias.asname or alias.name))
                if in_function:
                    relative = isinstance(node, ast.ImportFrom) and node.level > 0
                    modules = (
                        [node.module or ""] if isinstance(node, ast.ImportFrom)
                        else [alias.name for alias in node.names]
                    )
                    if relative or any(_module_of(name) != "library" for name in modules):
                        doubtful("an import in a function", node)
    return _Part("\n".join(map(ast.dump, nodes)), frozenset(names), doubt)


@dataclass
class _Module:
    """The top level of one source file."""

    # Every definition of a name, in order
    definitions: dict[str, list[_Part]]
    # Values are computed in order, unlike functions
    order: list[tuple[str, str]]
    # What is neither a definition nor a comment
    others: list[_Part]
    classes: dict[str, ast.ClassDef]


@lru_cache(maxsize=256)
def _read_module(code: str) -> _Module:
    module = _Module({}, [], [], {})
    body = ast.parse(code).body

    def define(name: str, part: _Part, ordered: bool = True) -> None:
        module.definitions.setdefault(name, []).append(part)
        if ordered:
            module.order.append((name, part.content))

    for node in body:
        if isinstance(node, _FUNCTIONS):
            # Defaults and decorators are computed on the spot
            define(node.name, _part(node), ordered=bool(
                node.decorator_list or node.args.defaults or node.args.kw_defaults
            ))
        elif isinstance(node, ast.ClassDef):
            define(node.name, _part(node))
            module.classes[node.name] = node
        elif isinstance(node, ast.Assign) and all(
            isinstance(target, ast.Name) for target in node.targets
        ):
            for target in node.targets:
                define(target.id, _part(node))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            define(node.target.id, _part(node))
        elif isinstance(node, (ast.Import, ast.ImportFrom)) and all(
            alias.name != "*" for alias in node.names
        ):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                alone = (
                    ast.Import([alias]) if isinstance(node, ast.Import)
                    else ast.ImportFrom(node.module, [alias], node.level)
                )
                define(name, _part(alone, in_function=False))
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        else:
            module.others.append(_part(node, in_function=False))
    return module


def _changed_names(old: list[_Module], new: list[_Module]) -> dict[str, str]:
    """The names whose definitions differ between two versions of the same files."""
    changed: dict[str, str] = {}
    for before, after in zip(old, new):
        if [part.content for part in before.others] != [part.content for part in after.others]:
            raise _RunInFull("changed module-level code")
        for name in before.definitions.keys() | after.definitions.keys():
            versions = [
                [part.content for part in module.definitions.get(name, ())]
                for module in (before, after)
            ]
            if versions[0] != versions[1]:
                changed[name] = f"`{name}` changed"
        orders = [
            [item for item in module.order if item[0] not in changed]
            for module in (before, after)
        ]
        if orders[0] != orders[1]:
            raise _RunInFull("module-level code in another order")
    return changed


def _spread(changed: dict[str, str], definitions: dict[str, list[_Part]]) -> None:
    """Add the names of all definitions which can reach a changed one, or anything at all."""
    users: dict[str, list[str]] = {}
    for name, parts in definitions.items():
        for part in parts:
            for used in part.names:
                users.setdefault(used, []).append(name)
            if part.doubt is not None:
                changed.setdefault(name, part.doubt)
    remaining = list(changed)
    while remaining:
        name = remaining.pop()
        for user in users.get(name, ()):
            if user not in changed:
                changed[user] = changed[name]
                remaining.append(user)


def _user_classes(scene_class: type, modules: list[_Module]) -> list[tuple[type, ast.ClassDef]]:
    """The classes a scene is made of, up to those of the library, with their code."""
    from phanimlib.module_loader import ModuleLoader

    result = []
    for cls in scene_class.__mro__:
        name = cls.__module__
        if cls is object or name.partition(".")[0] == "phanimlib":
            continue
        if name in sys.modules and not ModuleLoader._is_user_defined_module(name):
            continue
        found = [module.classes[cls.__name__] for module in modules if cls.__name__ in module.classes]
        if len(found) != 1 or cls.__qualname__ != cls.__name__:
            raise _RunInFull(f"the code of {cls.__name__} was not found")
        result.append((cls, found[0]))
    return result


def _split_class(node: ast.ClassDef) -> tuple[_Part, dict[str, list[_Part]]]:
    """A class without its methods, and these."""
    methods: dict[str, list[_Part]] = {}
    rest = [*node.bases, *node.keywords, *node.decorator_list]
    for item in node.body:
        if isinstance(item, _FUNCTIONS):
            methods.setdefault(item.name, []).append(_part(item))
        elif not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant)):
            rest.append(item)
    return _part(*rest), methods


def _local_names(function: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            names.add(node.id)
        elif isinstance(node, (*_FUNCTIONS, ast.ClassDef)) and node is not function:
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names


def _find_construct(classes: list[tuple[type, ast.ClassDef]]) -> tuple[type, ast.FunctionDef]:
    for cls, node in classes:
        if "construct" in vars(cls):
            found = [
                item for item in node.body
                if isinstance(item, _FUNCTIONS) and item.name == "construct"
            ]
            if len(found) != 1:
                break
            return cls, found[0]
    raise _RunInFull("construct() was not found")


def _scope(function: ast.FunctionDef) -> list[str]:
    """What decides about a function besides the statements in it."""
    return [
        ast.dump(function.args), *map(ast.dump, function.decorator_list),
        *(
            ast.dump(node) for node in ast.walk(function)
            if isinstance(node, (ast.Global, ast.Nonlocal))
        ),
    ]


def _find(scene_class: type, old_sources: Sources, new_sources: Sources) -> CodeChanges:
    from phanimlib.scene.scene import Scene

    library = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
    paths = sorted(old_sources.keys() | new_sources.keys())
    if any(
        path.startswith(library) and old_sources.get(path) != new_sources.get(path)
        for path in paths
    ):
        raise _RunInFull("phanimlib itself changed")
    old = [_read_module(old_sources.get(path) or "") for path in paths]
    new = [_read_module(new_sources.get(path) or "") for path in paths]
    changed = _changed_names(old, new)

    classes = _user_classes(scene_class, new)
    owner, construct = _find_construct(classes)
    old_construct = None
    definitions: dict[str, list[_Part]] = {}
    for module in new:
        for name, parts in module.definitions.items():
            definitions.setdefault(name, []).extend(parts)
    fixed: list[_Part] = [part for module in new for part in module.others]

    # The scene's own classes are looked at method by method
    for cls, node in classes:
        name = cls.__name__
        before = [module.classes[name] for module in old if name in module.classes]
        if len(before) != 1:
            raise _RunInFull(f"{name} is new")
        rest, methods = _split_class(node)
        old_rest, old_methods = _split_class(before[0])
        if rest.content != old_rest.content:
            raise _RunInFull(f"the attributes or bases of {name} changed")
        fixed.append(rest)
        changed.pop(name, None)
        definitions.pop(name, None)
        if cls is owner:
            _, old_construct = _find_construct([(cls, before[0])])
            del methods["construct"], old_methods["construct"]
        for method in methods.keys() | old_methods.keys():
            versions = [
                [part.content for part in found.get(method, ())]
                for found in (old_methods, methods)
            ]
            if versions[0] != versions[1]:
                changed[method] = f"`{method}` changed"
            definitions.setdefault(method, []).extend(methods.get(method, ()))

    if _scope(construct) != _scope(old_construct):
        raise _RunInFull("the signature of construct() changed")
    statements = [_part(statement) for statement in construct.body]
    before = [ast.dump(statement) for statement in old_construct.body]
    first = next(
        (
            index for index, statement in enumerate(statements)
            if index >= len(before) or statement.content != before[index]
        ),
        len(statements),
    )
    reason = "the code changed"
    # A name which becomes a local one, or no longer is, means something else everywhere
    # in construct()
    scope = {
        name: f"`{name}` changed"
        for name in _local_names(construct) ^ _local_names(old_construct)
    }
    if changed:
        _spread(changed, definitions)
        for part in fixed:
            for name in part.names & changed.keys():
                raise _RunInFull(changed[name])
            if part.doubt is not None:
                raise _RunInFull(part.doubt)
        for cls, node in classes:
            for method in _split_class(node)[1]:
                # Those of the library are called without being named
                if method in changed and method != "construct" and hasattr(Scene, method):
                    raise _RunInFull(f"{method}(): {changed[method]}")
    for index, statement in enumerate(statements[:first]):
        names = sorted(statement.names & (changed.keys() | scope.keys()))
        doubt = statement.doubt if changed else None
        if names or doubt is not None:
            first = index
            reason = {**scope, **changed}[names[0]] if names else doubt
            break

    code = getattr(inspect.unwrap(vars(owner)["construct"]), "__code__", None)
    if code is None or code.co_name != "construct":
        raise _RunInFull("construct() is not a plain function")
    lines = [
        (node.lineno, node.end_lineno, part.content)
        for node, part in zip(construct.body, statements)
    ]
    return CodeChanges(lines, first, reason, code)


def find_changes(scene_class: type, old: Sources | None, new: Sources | None) -> CodeChanges:
    """
    Compare the code a scene was recorded with to the code of ``scene_class``. Where that
    leaves any doubt, no statement counts as unaffected and ``reason`` says why.
    """
    if not old or not new:
        return CodeChanges(reason="the code of the last run is not known")
    try:
        return _find(scene_class, old, new)
    except _RunInFull as answer:
        return CodeChanges(reason=str(answer))
