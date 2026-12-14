"""Python ASDL grammar tables for the ast_compact rendering. VENDORED, unchanged in meaning,
from mathesis commit 2c15c42 (2026-09-07): ``_PYTHON_ASDL`` and ``_asdl_fields_q`` from
mathesis/repr2x2/pyscope.py:295-447, ``_BUILTIN`` / ``ASDL`` / ``DROP_ALWAYS_NONE`` /
``ast_content_fields`` from scripts/rep23_prefix_repr_survey.py:342-383, and ``TYPE_CTORS`` /
``ENUM_TYPES`` / ``child_plan`` / ``HEAD_BASES`` / ``parse_head`` / ``structural_at`` /
``implicit_tag`` from scripts/rep23_compact_repr.py:175-313 -- the version that rendered
py_ast_423k (pack meta: render_serialiser scripts/rep23_compact_repr.serialize_compact).
These are facts about Python 3.12 syntax shared by encoder and decoder, not encoder choices.
Standard library only."""
from __future__ import annotations

import keyword
import re

_PYTHON_ASDL = r"""
    mod = Module(stmt* body, type_ignore* type_ignores)
        | Interactive(stmt* body)
        | Expression(expr body)
        | FunctionType(expr* argtypes, expr returns)
    stmt = FunctionDef(identifier name, arguments args, stmt* body, expr* decorator_list, expr? returns, string? type_comment, type_param* type_params)
          | AsyncFunctionDef(identifier name, arguments args, stmt* body, expr* decorator_list, expr? returns, string? type_comment, type_param* type_params)
          | ClassDef(identifier name, expr* bases, keyword* keywords, stmt* body, expr* decorator_list, type_param* type_params)
          | Return(expr? value)
          | Delete(expr* targets)
          | Assign(expr* targets, expr value, string? type_comment)
          | TypeAlias(expr name, type_param* type_params, expr value)
          | AugAssign(expr target, operator op, expr value)
          | AnnAssign(expr target, expr annotation, expr? value, int simple)
          | For(expr target, expr iter, stmt* body, stmt* orelse, string? type_comment)
          | AsyncFor(expr target, expr iter, stmt* body, stmt* orelse, string? type_comment)
          | While(expr test, stmt* body, stmt* orelse)
          | If(expr test, stmt* body, stmt* orelse)
          | With(withitem* items, stmt* body, string? type_comment)
          | AsyncWith(withitem* items, stmt* body, string? type_comment)
          | Match(expr subject, match_case* cases)
          | Raise(expr? exc, expr? cause)
          | Try(stmt* body, excepthandler* handlers, stmt* orelse, stmt* finalbody)
          | TryStar(stmt* body, excepthandler* handlers, stmt* orelse, stmt* finalbody)
          | Assert(expr test, expr? msg)
          | Import(alias* names)
          | ImportFrom(identifier? module, alias* names, int? level)
          | Global(identifier* names)
          | Nonlocal(identifier* names)
          | Expr(expr value)
          | Pass | Break | Continue
    expr = BoolOp(boolop op, expr* values)
         | NamedExpr(expr target, expr value)
         | BinOp(expr left, operator op, expr right)
         | UnaryOp(unaryop op, expr operand)
         | Lambda(arguments args, expr body)
         | IfExp(expr test, expr body, expr orelse)
         | Dict(expr* keys, expr* values)
         | Set(expr* elts)
         | ListComp(expr elt, comprehension* generators)
         | SetComp(expr elt, comprehension* generators)
         | DictComp(expr key, expr value, comprehension* generators)
         | GeneratorExp(expr elt, comprehension* generators)
         | Await(expr value)
         | Yield(expr? value)
         | YieldFrom(expr value)
         | Compare(expr left, cmpop* ops, expr* comparators)
         | Call(expr func, expr* args, keyword* keywords)
         | FormattedValue(expr value, int conversion, expr? format_spec)
         | JoinedStr(expr* values)
         | Constant(constant value, string? kind)
         | Attribute(expr value, identifier attr, expr_context ctx)
         | Subscript(expr value, expr slice, expr_context ctx)
         | Starred(expr value, expr_context ctx)
         | Name(identifier id, expr_context ctx)
         | List(expr* elts, expr_context ctx)
         | Tuple(expr* elts, expr_context ctx)
         | Slice(expr? lower, expr? upper, expr? step)
    expr_context = Load | Store | Del
    boolop = And | Or
    operator = Add | Sub | Mult | MatMult | Div | Mod | Pow | LShift | RShift | BitOr | BitXor | BitAnd | FloorDiv
    unaryop = Invert | Not | UAdd | USub
    cmpop = Eq | NotEq | Lt | LtE | Gt | GtE | Is | IsNot | In | NotIn
    comprehension = (expr target, expr iter, expr* ifs, int is_async)
    excepthandler = ExceptHandler(expr? type, identifier? name, stmt* body)
    arguments = (arg* posonlyargs, arg* args, arg? vararg, arg* kwonlyargs, expr* kw_defaults, arg? kwarg, expr* defaults)
    arg = (identifier arg, expr? annotation, string? type_comment)
    keyword = (identifier? arg, expr value)
    alias = (identifier name, identifier? asname)
    withitem = (expr context_expr, expr? optional_vars)
    match_case = (pattern pattern, expr? guard, stmt* body)
    pattern = MatchValue(expr value)
            | MatchSingleton(constant value)
            | MatchSequence(pattern* patterns)
            | MatchMapping(expr* keys, pattern* patterns, identifier? rest)
            | MatchClass(expr cls, pattern* patterns, identifier* kwd_attrs, pattern* kwd_patterns)
            | MatchStar(identifier? name)
            | MatchAs(pattern? pattern, identifier? name)
            | MatchOr(pattern* patterns)
    type_ignore = TypeIgnore(int lineno, string tag)
    type_param = TypeVar(identifier name, expr? bound)
               | ParamSpec(identifier name)
               | TypeVarTuple(identifier name)
"""


def _asdl_fields_q(s: str) -> list[tuple[str, str, str]]:
    """``(field_type, field_name, quantifier)`` per field of one constructor."""
    out = []
    for part in s.split(","):
        part = part.strip()
        if part:
            ty, name = part.split()
            out.append((ty.rstrip("*?"), name, ty[-1] if ty[-1] in "*?" else ""))
    return out


_BUILTIN = frozenset({"identifier", "int", "string", "constant", "expr_context"})
_DEF_RE = r"^\s*(\w+)\s*=\s*(.*?)(?=^\s*\w+\s*=|\Z)"


def _asdl_ctors() -> dict[str, list[tuple[str, str, str]]]:
    out: dict[str, list[tuple[str, str, str]]] = {}
    for m in re.finditer(_DEF_RE, _PYTHON_ASDL, re.S | re.M):
        tname, body = m.group(1), " ".join(m.group(2).split())
        if body.startswith("("):
            out[tname] = _asdl_fields_q(body[1: body.index(")")])
            continue
        for alt in body.split("|"):
            alt = alt.strip()
            if "(" in alt:
                out[alt[: alt.index("(")].strip()] = _asdl_fields_q(alt[alt.index("(") + 1: alt.rindex(")")])
            elif alt:
                out[alt] = []
    return out


ASDL = _asdl_ctors()
DROP_ALWAYS_NONE = frozenset({"type_comment", "kind"})


def ast_content_fields(tag: str) -> list[tuple[str, str, str]]:
    return [(n, t, q) for t, n, q in ASDL.get(tag, [])
            if t in _BUILTIN and t != "expr_context" and n not in DROP_ALWAYS_NONE]


def _type_ctors() -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for m in re.finditer(_DEF_RE, _PYTHON_ASDL, re.S | re.M):
        tname, body = m.group(1), " ".join(m.group(2).split())
        if body.startswith("("):
            out[tname] = (tname,)
            continue
        out[tname] = tuple((a[: a.index("(")].strip() if "(" in a else a)
                           for a in (x.strip() for x in body.split("|")) if a)
    return out


TYPE_CTORS = _type_ctors()
ENUM_TYPES = frozenset(t for t, ctors in TYPE_CTORS.items()
                       if t not in _BUILTIN and ctors and all(not ASDL.get(c) for c in ctors))


def child_plan(tag: str) -> list[tuple[str, str, str, bool]]:
    """``(field, ASDL type, quantifier, folds into the head)`` per child field, ASDL order."""
    return [(name, ty, quant, ty in ENUM_TYPES and quant == "")
            for ty, name, quant in ASDL.get(tag, []) if ty not in _BUILTIN]


def var_fields(tag: str) -> list[tuple[str, str, str, bool]]:
    return [f for f in child_plan(tag) if not f[3] and f[2] in ("?", "*")]


def _head_bases() -> dict[str, tuple[str, tuple[str, ...]]]:
    out: dict[str, tuple[str, tuple[str, ...]]] = {}
    for tag in [*ASDL, "Hole"]:
        combos: list[tuple[str, ...]] = [()]
        for ty in [ty for _n, ty, _q, fold in child_plan(tag) if fold]:
            combos = [(*c, ctor) for c in combos for ctor in TYPE_CTORS[ty]]
        for combo in combos:
            key = tag + "".join("_" + c for c in combo)
            if key in out and out[key] != (tag, combo):
                raise ValueError(f"head atom {key!r} is ambiguous")
            out[key] = (tag, combo)
    return out


HEAD_BASES = _head_bases()
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_SHAPE_RE = re.compile(r"_n(\d+(?:_\d+)*)\Z")


def parse_head(atom: str) -> tuple[str, tuple[str, ...], tuple[int, ...]] | None:
    if not _IDENT_RE.match(atom):
        return None
    m = _SHAPE_RE.search(atom)
    got = HEAD_BASES.get(atom[: m.start()] if m else atom)
    if got is None:
        return None
    counts = tuple(int(x) for x in m.group(1).split("_")) if m else ()
    if len(counts) != len(var_fields(got[0])):
        return None
    return got[0], got[1], counts


def structural_at(slot_type: str | None, atom: str):
    got = parse_head(atom)
    if got is None:
        return None
    if got[0] == "Hole":
        return got
    if slot_type is None:
        return got if got[0] in TYPE_CTORS.get("mod", ()) else None
    return got if got[0] in TYPE_CTORS.get(slot_type, ()) else None


def implicit_tag(slot_type: str | None, atom: str) -> str:
    if slot_type == "expr":
        return "Name" if (_IDENT_RE.match(atom) and not keyword.iskeyword(atom)) else "Constant"
    ctors = TYPE_CTORS.get(slot_type or "", ())
    if len(ctors) != 1:
        raise ValueError(f"slot {slot_type!r} does not determine a tag for atom {atom!r}")
    return ctors[0]
