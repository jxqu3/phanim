"""Lower simple Python field functions into the Rust expression IR.

The supported subset is deliberately small: arithmetic, NumPy/math scalar
functions, comparisons, boolean logic, ``np.stack(..., axis=-1)``, column
indexing of the coordinate argument, local assignments and simple returns.
Everything read from outside the function (a closure or global number,
``tracker.get_value()``, ``obj.attr`` or ``state["key"]``) becomes a binding
that Python reads once per top-level call and passes to Rust, so a changed or
reassigned name is seen as it is by the Python function.

Anything outside this subset raises ``UnsupportedExpression`` internally and
``try_lower_function`` returns ``None`` so callers use the Python callback
fallback.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import textwrap
from typing import Any, Callable, Optional

import numpy as np


class UnsupportedExpression(Exception):
    """Raised when a field function cannot be lowered to the expression IR."""


_FUNCTIONS = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "arcsin": "asin",
    "acos": "acos",
    "arccos": "acos",
    "atan": "atan",
    "arctan": "atan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "exp": "exp",
    "log": "log",
    "log10": "log10",
    "sqrt": "sqrt",
    "abs": "abs",
    "fabs": "abs",
    "floor": "floor",
    "ceil": "ceil",
    "sign": "sign",
    "square": "square",
    "hypot": "hypot",
    "atan2": "atan2",
    "arctan2": "atan2",
    "power": "power",
    "minimum": "minimum",
    "maximum": "maximum",
    "clip": "clip",
    "radians": "radians",
    "degrees": "degrees",
    "deg2rad": "radians",
    "rad2deg": "degrees",
}

_BUILTINS = {"abs": "abs", "min": "minimum", "max": "maximum", "pow": "power"}

_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
}

_BIN_OPS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.Pow: "**",
    ast.Mod: "%",
}

_CMP_OPS = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _constant(value: float) -> dict:
    return {"op": "const", "v": float(value)}


class _Lowerer:
    def __init__(self, params: list[str], names: dict[str, Callable[[], Any]]):
        self.defined = set(params)
        # Reads of the closure and global names, looked up afresh on every call
        self.names = names
        self.binding_thunks: list[tuple[str, Callable[[], Any]]] = []
        self.binding_indices: dict[tuple, int] = {}

    def add_binding(self, key: tuple, thunk: Callable[[], Any]) -> dict:
        index = self.binding_indices.get(key)
        if index is None:
            index = len(self.binding_thunks)
            self.binding_indices[key] = index
            self.binding_thunks.append((repr(key), thunk))
        return {"op": "binding", "index": index}

    def resolve_object(self, node: ast.AST) -> tuple[tuple, Callable[[], Any]]:
        """The binding key of an outside object and a thunk which reads it."""
        if isinstance(node, ast.Name):
            thunk = self.names.get(node.id)
            if thunk is None:
                raise UnsupportedExpression(f"unknown closure name {node.id!r}")
            return ("name", node.id), thunk
        if isinstance(node, ast.Attribute):
            base_key, base = self.resolve_object(node.value)
            attr = node.attr
            thunk = lambda: getattr(base(), attr)
            try:
                thunk()
            except Exception as error:
                raise UnsupportedExpression(f"cannot read attribute {attr!r}") from error
            return ("attr", base_key, attr), thunk
        raise UnsupportedExpression("unsupported closure object expression")

    def lower(self, node: ast.AST) -> dict:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (bool, np.bool_)):
                return _constant(1.0 if node.value else 0.0)
            if _is_number(node.value):
                return _constant(float(node.value))
            raise UnsupportedExpression(f"unsupported constant {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in self.defined:
                return {"op": "var", "name": node.id}
            thunk = self.names.get(node.id)
            if thunk is not None and _is_number(thunk()):
                return self.add_binding(("name", node.id), thunk)
            raise UnsupportedExpression(f"unsupported name {node.id!r}")
        if isinstance(node, ast.BinOp):
            kind = _BIN_OPS.get(type(node.op))
            if kind is None:
                raise UnsupportedExpression(f"unsupported binary operator {type(node.op).__name__}")
            return {
                "op": "bin",
                "kind": kind,
                "a": self.lower(node.left),
                "b": self.lower(node.right),
            }
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                kind = "-"
            elif isinstance(node.op, ast.UAdd):
                kind = "+"
            elif isinstance(node.op, ast.Not):
                kind = "not"
            else:
                raise UnsupportedExpression(
                    f"unsupported unary operator {type(node.op).__name__}"
                )
            return {"op": "un", "kind": kind, "a": self.lower(node.operand)}
        if isinstance(node, ast.Compare):
            left = node.left
            parts = []
            for op, right in zip(node.ops, node.comparators):
                kind = _CMP_OPS.get(type(op))
                if kind is None:
                    raise UnsupportedExpression(
                        f"unsupported comparison {type(op).__name__}"
                    )
                parts.append(
                    {
                        "op": "bin",
                        "kind": kind,
                        "a": self.lower(left),
                        "b": self.lower(right),
                    }
                )
                left = right
            result = parts[0]
            for part in parts[1:]:
                result = {"op": "bool", "kind": "and", "a": result, "b": part}
            return result
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                kind = "and"
            elif isinstance(node.op, ast.Or):
                kind = "or"
            else:
                raise UnsupportedExpression("unsupported boolean operator")
            values = [self.lower(value) for value in node.values]
            result = values[0]
            for value in values[1:]:
                result = {"op": "bool", "kind": kind, "a": result, "b": value}
            return result
        if isinstance(node, ast.IfExp):
            return {
                "op": "where",
                "a": self.lower(node.test),
                "b": self.lower(node.body),
                "c": self.lower(node.orelse),
            }
        if isinstance(node, ast.Subscript):
            return self.lower_subscript(node)
        if isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in ("np", "numpy", "math")
                and node.attr in _CONSTANTS
            ):
                return _constant(_CONSTANTS[node.attr])
            return self.add_binding(*self.resolve_object(node))
        if isinstance(node, ast.Call):
            return self.lower_call(node)
        raise UnsupportedExpression(f"unsupported expression {type(node).__name__}")

    def lower_subscript(self, node: ast.Subscript) -> dict:
        # Coordinate column: coords[:, i] or coords[..., i].
        if isinstance(node.value, ast.Name) and node.value.id in self.defined:
            slice_node = node.slice
            if isinstance(slice_node, ast.Tuple) and len(slice_node.elts) == 2:
                first, second = slice_node.elts
                first_ok = (
                    isinstance(first, ast.Slice)
                    and first.lower is None
                    and first.upper is None
                    and first.step is None
                ) or isinstance(first, ast.Ellipsis)
                if first_ok and isinstance(second, ast.Constant) and isinstance(
                    second.value, int
                ):
                    index = second.value
                    if index < 0:
                        raise UnsupportedExpression("negative column index is not supported")
                    return {
                        "op": "column",
                        "a": {"op": "var", "name": node.value.id},
                        "index": index,
                    }
            raise UnsupportedExpression("unsupported subscript on a local value")
        # Dynamic closure lookup, for example state["offset"].
        base_key, base = self.resolve_object(node.value)
        if isinstance(node.slice, ast.Constant) and isinstance(
            node.slice.value, (str, int, float)
        ):
            value = node.slice.value
            thunk = lambda: base()[value]
            return self.add_binding(("item", base_key, value), thunk)
        if isinstance(node.slice, ast.Name):
            key = self.names.get(node.slice.id)
            if key is not None and isinstance(key(), (str, int, float)):
                thunk = lambda: base()[key()]
                return self.add_binding(("item", base_key, ("name", node.slice.id)), thunk)
        raise UnsupportedExpression("unsupported subscript key")

    def lower_call(self, node: ast.Call) -> dict:
        if isinstance(node.func, ast.Attribute):
            owner = node.func.value
            name = node.func.attr
            if isinstance(owner, ast.Name) and owner.id in ("np", "numpy", "math"):
                if name in ("stack", "column_stack"):
                    axis = None
                    for keyword in node.keywords:
                        if keyword.arg == "axis" and isinstance(
                            keyword.value, ast.Constant
                        ):
                            axis = keyword.value.value
                        elif keyword.arg == "axis" and isinstance(
                            keyword.value, ast.UnaryOp
                        ) and isinstance(keyword.value.op, ast.USub) and isinstance(
                            keyword.value.operand, ast.Constant
                        ):
                            axis = -keyword.value.operand.value
                        else:
                            raise UnsupportedExpression("unsupported stack keyword")
                    if name == "stack" and axis != -1:
                        raise UnsupportedExpression("stack needs axis=-1")
                    if not node.args or node.keywords and any(
                        kw.arg != "axis" for kw in node.keywords
                    ):
                        raise UnsupportedExpression("unsupported stack arguments")
                    items = node.args[0]
                    if not isinstance(items, (ast.List, ast.Tuple)):
                        raise UnsupportedExpression("stack needs a list or tuple")
                    return {
                        "op": "stack",
                        "args": [self.lower(item) for item in items.elts],
                    }
                if name in _FUNCTIONS:
                    if node.keywords:
                        raise UnsupportedExpression("keyword arguments are not supported")
                    if name in ("hypot", "atan2", "arctan2", "power", "minimum", "maximum"):
                        if len(node.args) != 2:
                            raise UnsupportedExpression(f"{name} needs 2 arguments")
                    elif name == "clip":
                        if len(node.args) != 3:
                            raise UnsupportedExpression("clip needs 3 arguments")
                    else:
                        if len(node.args) != 1:
                            raise UnsupportedExpression(f"{name} needs 1 argument")
                    return {
                        "op": "call",
                        "name": _FUNCTIONS[name],
                        "args": [self.lower(arg) for arg in node.args],
                    }
                if name == "where":
                    if node.keywords or len(node.args) != 3:
                        raise UnsupportedExpression("where needs 3 arguments")
                    return {
                        "op": "where",
                        "a": self.lower(node.args[0]),
                        "b": self.lower(node.args[1]),
                        "c": self.lower(node.args[2]),
                    }
                raise UnsupportedExpression(f"unsupported numpy/math call {name!r}")
            if node.func.attr == "get_value":
                if node.args or node.keywords:
                    raise UnsupportedExpression("get_value takes no arguments")
                base_key, base = self.resolve_object(owner)
                thunk = lambda: base().get_value()
                return self.add_binding(("get_value", base_key), thunk)
            raise UnsupportedExpression("unsupported method call")
        if isinstance(node.func, ast.Name):
            name = node.func.id
            if name in _BUILTINS:
                if node.keywords:
                    raise UnsupportedExpression("keyword arguments are not supported")
                target = _BUILTINS[name]
                if len(node.args) == 1 and name == "abs":
                    return {
                        "op": "call",
                        "name": "abs",
                        "args": [self.lower(node.args[0])],
                    }
                if len(node.args) == 2 and name in ("min", "max", "pow"):
                    return {
                        "op": "call",
                        "name": target,
                        "args": [self.lower(arg) for arg in node.args],
                    }
                raise UnsupportedExpression(f"unsupported call to {name!r}")
            raise UnsupportedExpression(f"unsupported function call {name!r}")
        raise UnsupportedExpression("unsupported call target")


class LoweredProgram:
    """A lowered program with dynamic binding thunks."""

    def __init__(
        self,
        params: list[str],
        locals_ir: list[dict],
        result_ir: dict,
        binding_thunks: list[tuple[str, Callable[[], Any]]],
    ):
        self.params = tuple(params)
        self.locals_ir = locals_ir
        self.result_ir = result_ir
        self.binding_thunks = tuple(binding_thunks)
        self.json = json.dumps(
            {
                "params": list(params),
                "binding_count": len(binding_thunks),
                "locals": locals_ir,
                "result": result_ir,
            },
            separators=(",", ":"),
        )
        self._program = None

    @property
    def program(self):
        if self._program is None:
            from phanimlib import _phanim

            self._program = _phanim.ExprProgram(self.json)
        return self._program

    def evaluate_bindings(self) -> list[float]:
        values = []
        for name, thunk in self.binding_thunks:
            value = thunk()
            if not _is_number(value):
                raise TypeError(
                    f"dynamic binding {name} returned a non-number value "
                    f"of type {type(value).__name__}"
                )
            values.append(float(value))
        return values


def _extract_parts(func: Callable) -> tuple[list[str], list[tuple[str, ast.AST]], ast.AST]:
    try:
        source = textwrap.dedent(inspect.getsource(func))
        module = ast.parse(source)
    except (OSError, TypeError, SyntaxError) as error:
        raise UnsupportedExpression("cannot read function source") from error

    function_def = next(
        (node for node in module.body if isinstance(node, ast.FunctionDef)), None
    )
    if function_def is not None:
        arguments = function_def.args
        if (
            arguments.vararg
            or arguments.kwarg
            or arguments.kwonlyargs
            or arguments.defaults
            or arguments.kw_defaults
        ):
            raise UnsupportedExpression("unsupported function signature")
        params = [arg.arg for arg in arguments.posonlyargs + arguments.args]
        statements = list(function_def.body)
        if not statements:
            raise UnsupportedExpression("empty function body")
        return_node = statements[-1]
        if not isinstance(return_node, ast.Return) or return_node.value is None:
            raise UnsupportedExpression("function must end with a return expression")
        locals_ast: list[tuple[str, ast.AST]] = []
        for statement in statements[:-1]:
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
            ):
                locals_ast.append((statement.targets[0].id, statement.value))
            else:
                raise UnsupportedExpression(
                    f"unsupported statement {type(statement).__name__}"
                )
        return params, locals_ast, return_node.value

    lambdas = [node for node in ast.walk(module) if isinstance(node, ast.Lambda)]
    if len(lambdas) != 1:
        # The source is of whole lines, so with several there is no telling which it is
        raise UnsupportedExpression("no function or single lambda found")
    lambda_node = lambdas[0]
    arguments = lambda_node.args
    if (
        arguments.vararg
        or arguments.kwarg
        or arguments.kwonlyargs
        or arguments.defaults
        or arguments.kw_defaults
    ):
        raise UnsupportedExpression("unsupported lambda signature")
    params = [arg.arg for arg in arguments.posonlyargs + arguments.args]
    return params, [], lambda_node.body


def _outside_names(func: Callable) -> dict[str, Callable[[], Any]]:
    """A thunk for each closure and global name ``func`` can read."""
    closure = inspect.getclosurevars(func)
    function = func.__func__ if inspect.ismethod(func) else func
    names: dict[str, Callable[[], Any]] = {
        name: lambda name=name: function.__globals__[name] for name in closure.globals
    }
    for name, cell in zip(function.__code__.co_freevars, function.__closure__ or ()):
        names[name] = lambda cell=cell: cell.cell_contents
    return names


def lower_function(func: Callable, expected_arity: Optional[int] = None) -> LoweredProgram:
    """Lower ``func`` to the IR. Raises ``UnsupportedExpression`` on failure."""
    if not callable(func) or hasattr(func, "__wrapped__"):
        # The source of a decorated function leaves out what the decorator does
        raise UnsupportedExpression("not a plain function")
    try:
        names = _outside_names(func)
    except (TypeError, ValueError) as error:
        raise UnsupportedExpression("cannot inspect closure") from error
    params, locals_ast, result_ast = _extract_parts(func)
    if expected_arity is not None and len(params) != expected_arity:
        raise UnsupportedExpression(
            f"expected {expected_arity} parameters, got {len(params)}"
        )
    lowerer = _Lowerer(params, names)
    locals_ir = []
    for name, expr_node in locals_ast:
        lowered = lowerer.lower(expr_node)
        lowerer.defined.add(name)
        locals_ir.append({"name": name, "expr": lowered})
    result_ir = lowerer.lower(result_ast)
    return LoweredProgram(params, locals_ir, result_ir, lowerer.binding_thunks)


# Shapes used to check that a lowered program can actually run. A program that
# only parses may still fail in the evaluator for the shapes callers use (for
# example arithmetic over the coordinate matrix), so it is probed before being
# accepted, and the Python callback is kept when the probe fails.
_PROBE_COORDS = np.array([
    [0.0, 1.0, -1.0, 0.5],
    [1.0, 0.0, 0.5, -1.0],
    [-1.0, 0.5, 0.0, 1.0],
])


def _probe_program(lowered: LoweredProgram, expected_arity: Optional[int]) -> None:
    program = lowered.program
    # Zero bindings: only shapes matter here, not the values.
    bindings = [0.0] * program.binding_count()
    if expected_arity == 1:
        # Vector fields take an (N, dim) coordinate matrix. Any of the usual
        # dimensions may be the real one, and a program may fix its output
        # width, so it is accepted if it runs for any of them.
        last_error: Exception | None = None
        for dim in (2, 3, 4):
            try:
                program.eval_vector_field(_PROBE_COORDS[:, :dim], bindings)
                return
            except Exception as error:
                last_error = error
        assert last_error is not None
        raise last_error
    if expected_arity == 3:
        # Scalar grid programs take three equal-length row vectors.
        xs = np.array([-1.0, 0.0, 1.0])
        ys = np.array([0.5, -0.5, 0.25])
        zs = np.array([0.0, 1.0, -1.0])
        program.eval_grid(xs, ys, zs, bindings)


def try_lower_function(func: Callable, expected_arity: Optional[int] = None) -> Optional[LoweredProgram]:
    """Return a validated lowered program, or None to request the callback path."""
    try:
        lowered = lower_function(func, expected_arity=expected_arity)
        # Force Rust validation now so malformed IR falls back cleanly, and
        # check that it can run for the shapes the callers will pass.
        _ = lowered.program
        _probe_program(lowered, expected_arity)
    except Exception:
        return None
    return lowered
