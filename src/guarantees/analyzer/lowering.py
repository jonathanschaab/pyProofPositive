"""Stage 3 lowering: restricted Python AST -> SSA CFG + ghost resource instrumentation."""

from __future__ import annotations

import ast

from guarantees.analyzer.cost_model import (
    DEFAULT_MEMORY_MODEL,
    MemoryModel,
    lookup_primitive_cost,
)
from guarantees.analyzer.ir import (
    AssignInstr,
    BasicBlock,
    BranchInstr,
    ExprInstr,
    GhostAlloc,
    GhostTick,
    IndexSetInstr,
    IRInstr,
    JumpInstr,
    LoopIR,
    PhiInstr,
    RaiseInstr,
    ReturnInstr,
    SSACFG,
    SSAVar,
    StaticType,
    TaintOp,
    UnknownType,
    parse_type_annotation,
)
from guarantees.analyzer.parser import ParsedFunction, ParsedModule
from guarantees.analyzer.results import SourceLocation
from guarantees.analyzer.scope import collect_target_names


def lower_to_ssa(
    fn: ParsedFunction,
    mod: ParsedModule,
    *,
    memory_model: MemoryModel = DEFAULT_MEMORY_MODEL,
) -> SSACFG:
    """Lower ``fn`` into an immutable :class:`SSACFG` with ghost tick/alloc/taint counters."""
    builder = _SSABuilder(fn, mod, memory_model)
    return builder.build()


def collect_modified_vars(stmts: list[ast.stmt]) -> frozenset[str]:
    """Collect all variable names assigned or mutated inside ``stmts``."""
    modified: set[str] = set()
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                _add_modified_target(tgt, modified)
        elif isinstance(node, ast.AugAssign):
            _add_modified_target(node.target, modified)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            _add_modified_target(node.target, modified)
        elif isinstance(node, ast.NamedExpr):
            modified.add(node.target.id)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            for name, _ in collect_target_names(node.target):
                modified.add(name)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {
                "append",
                "extend",
                "pop",
                "insert",
                "remove",
                "clear",
                "sort",
                "reverse",
                "update",
                "setdefault",
                "add",
                "discard",
            }:
                root = _root_name(node.func.value)
                if root is not None:
                    modified.add(root)
        stack.extend(ast.iter_child_nodes(node))
    return frozenset(modified)


def _add_modified_target(tgt: ast.AST, out: set[str]) -> None:
    if isinstance(tgt, ast.Name):
        out.add(tgt.id)
    elif isinstance(tgt, (ast.Subscript, ast.Attribute)):
        root = _root_name(tgt.value)
        if root is not None:
            out.add(root)
    else:
        for name, _ in collect_target_names(tgt):
            out.add(name)


def _root_name(node: ast.AST) -> str | None:
    cur = node
    while isinstance(cur, (ast.Subscript, ast.Attribute)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


class _MutableBlock:
    def __init__(self, bid: int, label: str) -> None:
        self.id = bid
        self.label = label
        self.instrs: list[IRInstr] = []
        self.preds: list[int] = []
        self.succs: list[int] = []

    def is_terminated(self) -> bool:
        return bool(self.instrs) and isinstance(
            self.instrs[-1], (ReturnInstr, RaiseInstr, BranchInstr, JumpInstr)
        )


class _SSABuilder:
    def __init__(self, fn: ParsedFunction, mod: ParsedModule, mem: MemoryModel) -> None:
        self.fn = fn
        self.mod = mod
        self.mem = mem
        self._next_bb = 0
        self._versions: dict[str, int] = {}
        self._blocks: dict[int, _MutableBlock] = {}
        self._loops: list[LoopIR] = []
        self.param_types: dict[str, StaticType] = {}
        args = fn.node.args
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            self.param_types[arg.arg] = parse_type_annotation(arg.annotation)
        self.return_type = parse_type_annotation(fn.node.returns)

    def _loc(self, node: ast.AST) -> SourceLocation:
        return SourceLocation.from_node(self.fn.filename, node)

    def _new_block(self, label: str) -> _MutableBlock:
        bb = _MutableBlock(self._next_bb, label)
        self._next_bb += 1
        self._blocks[bb.id] = bb
        return bb

    def _fresh_var(self, name: str, typ: StaticType | None = None) -> SSAVar:
        ver = self._versions.get(name, 0)
        self._versions[name] = ver + 1
        return SSAVar(name=name, version=ver, typ=typ or self.param_types.get(name, UnknownType()))

    def _connect(self, src: _MutableBlock, dst: _MutableBlock) -> None:
        if dst.id not in src.succs:
            src.succs.append(dst.id)
        if src.id not in dst.preds:
            dst.preds.append(src.id)

    def _emit_expr_ghosts(self, expr: ast.AST, bb: _MutableBlock) -> None:
        """Emit ghost ``__ticks`` and ``__bytes_allocated`` instructions for ``expr``."""
        loc = self._loc(expr)
        bb.instrs.append(GhostTick(cost_expr="1", units=1, location=loc))
        scope = self.mod.scope
        fn_scope_id = id(self.fn.node)
        for node in ast.walk(expr):
            if isinstance(node, ast.List):
                bb.instrs.append(
                    GhostAlloc(
                        kind="list",
                        base_bytes=self.mem.list_header_bytes,
                        per_item_bytes=self.mem.list_slot_bytes,
                        count_expr=ast.Constant(value=len(node.elts)),
                        location=self._loc(node),
                    )
                )
            elif isinstance(node, ast.Tuple):
                bb.instrs.append(
                    GhostAlloc(
                        kind="tuple",
                        base_bytes=self.mem.tuple_header_bytes,
                        per_item_bytes=self.mem.tuple_slot_bytes,
                        count_expr=ast.Constant(value=len(node.elts)),
                        location=self._loc(node),
                    )
                )
            elif isinstance(node, ast.Dict):
                bb.instrs.append(
                    GhostAlloc(
                        kind="dict",
                        base_bytes=self.mem.dict_header_bytes,
                        per_item_bytes=self.mem.dict_entry_bytes,
                        count_expr=ast.Constant(value=len(node.keys)),
                        location=self._loc(node),
                    )
                )
            elif isinstance(node, ast.Set):
                bb.instrs.append(
                    GhostAlloc(
                        kind="set",
                        base_bytes=self.mem.set_header_bytes,
                        per_item_bytes=self.mem.set_entry_bytes,
                        count_expr=ast.Constant(value=len(node.elts)),
                        location=self._loc(node),
                    )
                )
            elif isinstance(node, ast.Call) and scope is not None:
                ref = scope.resolve_call(node.func, fn_scope_id)
                prim_cost = lookup_primitive_cost(ref.canonical)
                if prim_cost is not None:
                    bb.instrs.append(
                        GhostTick(
                            cost_expr=prim_cost.format_inner(),
                            units=1,
                            location=self._loc(node),
                        )
                    )
                if ref.canonical in ("list.append", "builtins.list.append"):
                    bb.instrs.append(
                        GhostAlloc(
                            kind="list_append",
                            base_bytes=0,
                            per_item_bytes=self.mem.list_slot_bytes,
                            count_expr=ast.Constant(value=1),
                            location=self._loc(node),
                        )
                    )
                elif ref.canonical in ("builtins.list", "list.copy", "builtins.list.copy"):
                    src_arg = node.args[0] if node.args else (
                        node.func.value if isinstance(node.func, ast.Attribute) else None
                    )
                    cnt = ast.Call(func=ast.Name(id="len", ctx=ast.Load()), args=[src_arg], keywords=[]) if src_arg is not None else ast.Constant(value=0)
                    bb.instrs.append(
                        GhostAlloc(
                            kind="list_copy",
                            base_bytes=self.mem.list_header_bytes,
                            per_item_bytes=self.mem.list_slot_bytes,
                            count_expr=cnt,
                            location=self._loc(node),
                        )
                    )
                elif ref.canonical in ("set.add", "builtins.set.add"):
                    bb.instrs.append(
                        GhostAlloc(
                            kind="set_add",
                            base_bytes=0,
                            per_item_bytes=self.mem.set_entry_bytes,
                            count_expr=ast.Constant(value=1),
                            location=self._loc(node),
                        )
                    )
            elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
                bb.instrs.append(
                    GhostAlloc(
                        kind="slice",
                        base_bytes=self.mem.list_header_bytes,
                        per_item_bytes=self.mem.list_slot_bytes,
                        count_expr=ast.Call(
                            func=ast.Name(id="len", ctx=ast.Load()),
                            args=[node.value],
                            keywords=[],
                        ),
                        location=self._loc(node),
                    )
                )
            elif isinstance(node, ast.Compare):
                for op in node.ops:
                    if isinstance(op, (ast.In, ast.NotIn)):
                        bb.instrs.append(
                            GhostTick(cost_expr="n", units=1, location=self._loc(node))
                        )

    def _lower_stmts(
        self,
        stmts: list[ast.stmt],
        bb: _MutableBlock,
        env: dict[str, SSAVar],
        loop_targets: tuple[_MutableBlock, _MutableBlock] | None = None,
    ) -> tuple[_MutableBlock, dict[str, SSAVar]]:
        cur_bb = bb
        cur_env = dict(env)

        for stmt in stmts:
            if cur_bb.is_terminated():
                break
            loc = self._loc(stmt)

            if isinstance(stmt, ast.Assign):
                self._emit_expr_ghosts(stmt.value, cur_bb)
                srcs = _expr_var_names(stmt.value)
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        sv = self._fresh_var(tgt.id)
                        cur_env[tgt.id] = sv
                        cur_bb.instrs.append(AssignInstr(target=sv, expr=stmt.value, location=loc))
                        cur_bb.instrs.append(TaintOp(target=tgt.id, sources=srcs, location=loc))
                    elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                        cur_bb.instrs.append(
                            IndexSetInstr(
                                container=tgt.value.id,
                                index=tgt.slice,
                                value=stmt.value,
                                location=loc,
                            )
                        )
                        cur_bb.instrs.append(
                            TaintOp(target=tgt.value.id, sources=(tgt.value.id, *srcs), location=loc)
                        )
                    else:
                        for name, _ in collect_target_names(tgt):
                            sv = self._fresh_var(name)
                            cur_env[name] = sv
                            cur_bb.instrs.append(AssignInstr(target=sv, expr=stmt.value, location=loc))
                            cur_bb.instrs.append(TaintOp(target=name, sources=srcs, location=loc))
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                self._emit_expr_ghosts(stmt.value, cur_bb)
                srcs = _expr_var_names(stmt.value)
                t = parse_type_annotation(stmt.annotation)
                if isinstance(stmt.target, ast.Name):
                    sv = self._fresh_var(stmt.target.id, t)
                    cur_env[stmt.target.id] = sv
                    cur_bb.instrs.append(AssignInstr(target=sv, expr=stmt.value, location=loc))
                    cur_bb.instrs.append(TaintOp(target=stmt.target.id, sources=srcs, location=loc))
            elif isinstance(stmt, ast.AugAssign):
                self._emit_expr_ghosts(stmt.value, cur_bb)
                if isinstance(stmt.target, ast.Name):
                    bin_expr = ast.BinOp(
                        left=ast.Name(id=stmt.target.id, ctx=ast.Load()),
                        op=stmt.op,
                        right=stmt.value,
                    )
                    ast.copy_location(bin_expr, stmt)
                    sv = self._fresh_var(stmt.target.id)
                    cur_env[stmt.target.id] = sv
                    cur_bb.instrs.append(AssignInstr(target=sv, expr=bin_expr, location=loc))
                    cur_bb.instrs.append(
                        TaintOp(
                            target=stmt.target.id,
                            sources=(stmt.target.id, *_expr_var_names(stmt.value)),
                            location=loc,
                        )
                    )
            elif isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    self._emit_expr_ghosts(stmt.value, cur_bb)
                cur_bb.instrs.append(ReturnInstr(value=stmt.value, location=loc))
            elif isinstance(stmt, ast.Raise):
                if stmt.exc is not None:
                    self._emit_expr_ghosts(stmt.exc, cur_bb)
                cur_bb.instrs.append(RaiseInstr(exc=stmt.exc, location=loc))
            elif isinstance(stmt, ast.Break) and loop_targets is not None:
                _, exit_bb = loop_targets
                cur_bb.instrs.append(JumpInstr(target_bb=exit_bb.id, location=loc))
                self._connect(cur_bb, exit_bb)
            elif isinstance(stmt, ast.Continue) and loop_targets is not None:
                hdr_bb, _ = loop_targets
                cur_bb.instrs.append(JumpInstr(target_bb=hdr_bb.id, location=loc))
                self._connect(cur_bb, hdr_bb)
            elif isinstance(stmt, ast.If):
                self._emit_expr_ghosts(stmt.test, cur_bb)
                then_bb = self._new_block(f"if_then_L{stmt.lineno}")
                else_bb = self._new_block(f"if_else_L{stmt.lineno}")
                join_bb = self._new_block(f"if_join_L{stmt.lineno}")
                cur_bb.instrs.append(
                    BranchInstr(cond=stmt.test, true_bb=then_bb.id, false_bb=else_bb.id, location=loc)
                )
                self._connect(cur_bb, then_bb)
                self._connect(cur_bb, else_bb)

                t_end, t_env = self._lower_stmts(stmt.body, then_bb, dict(cur_env), loop_targets)
                e_end, e_env = self._lower_stmts(stmt.orelse, else_bb, dict(cur_env), loop_targets)

                live_preds: list[tuple[_MutableBlock, dict[str, SSAVar]]] = []
                if not t_end.is_terminated():
                    t_end.instrs.append(JumpInstr(target_bb=join_bb.id, location=loc))
                    self._connect(t_end, join_bb)
                    live_preds.append((t_end, t_env))
                if not e_end.is_terminated():
                    e_end.instrs.append(JumpInstr(target_bb=join_bb.id, location=loc))
                    self._connect(e_end, join_bb)
                    live_preds.append((e_end, e_env))

                if not live_preds:
                    cur_bb = join_bb
                    cur_bb.instrs.append(ReturnInstr(value=None, location=loc))
                elif len(live_preds) == 1:
                    cur_bb = join_bb
                    cur_env = live_preds[0][1]
                else:
                    cur_bb = join_bb
                    merged_env: dict[str, SSAVar] = {}
                    for vname in sorted(set(t_env) | set(e_env)):
                        tv = t_env.get(vname)
                        ev = e_env.get(vname)
                        if tv is not None and ev is not None and tv != ev:
                            phi_t = self._fresh_var(vname, tv.typ)
                            join_bb.instrs.append(
                                PhiInstr(
                                    target=phi_t,
                                    incoming=((t_end.id, tv), (e_end.id, ev)),
                                    location=loc,
                                )
                            )
                            merged_env[vname] = phi_t
                        elif tv is not None:
                            merged_env[vname] = tv
                        elif ev is not None:
                            merged_env[vname] = ev
                    cur_env = merged_env
            elif isinstance(stmt, (ast.While, ast.For, ast.AsyncFor)):
                hdr_bb = self._new_block(f"loop_hdr_L{stmt.lineno}")
                body_bb = self._new_block(f"loop_body_L{stmt.lineno}")
                exit_bb = self._new_block(f"loop_exit_L{stmt.lineno}")

                pre_env = dict(cur_env)
                cur_bb.instrs.append(JumpInstr(target_bb=hdr_bb.id, location=loc))
                self._connect(cur_bb, hdr_bb)

                mod_vars = collect_modified_vars(stmt.body)
                if isinstance(stmt, (ast.For, ast.AsyncFor)):
                    mod_vars = mod_vars | frozenset(n for n, _ in collect_target_names(stmt.target))

                hdr_env = dict(cur_env)
                phi_placeholders: dict[str, SSAVar] = {}
                for vname in sorted(mod_vars):
                    if vname in pre_env:
                        phi_v = self._fresh_var(vname, pre_env[vname].typ)
                        hdr_env[vname] = phi_v
                        phi_placeholders[vname] = phi_v

                head_expr = stmt.test if isinstance(stmt, ast.While) else stmt.iter
                hdr_bb.instrs.append(GhostTick(cost_expr="1", units=1, location=loc))
                hdr_bb.instrs.append(
                    BranchInstr(cond=head_expr, true_bb=body_bb.id, false_bb=exit_bb.id, location=loc)
                )
                self._connect(hdr_bb, body_bb)
                self._connect(hdr_bb, exit_bb)

                before_ids = set(self._blocks)
                b_end, b_env = self._lower_stmts(
                    stmt.body, body_bb, dict(hdr_env), (hdr_bb, exit_bb)
                )
                if not b_end.is_terminated():
                    b_end.instrs.append(JumpInstr(target_bb=hdr_bb.id, location=loc))
                    self._connect(b_end, hdr_bb)
                body_ids = tuple(sorted((set(self._blocks) - before_ids) | {body_bb.id}))

                # Insert phi nodes at top of loop header
                phis: list[IRInstr] = []
                for vname, phi_v in phi_placeholders.items():
                    back_v = b_env.get(vname, phi_v)
                    phis.append(
                        PhiInstr(
                            target=phi_v,
                            incoming=((cur_bb.id, pre_env[vname]), (b_end.id, back_v)),
                            location=loc,
                        )
                    )
                hdr_bb.instrs = phis + hdr_bb.instrs

                anns = self.fn.loop_annotations.get(id(stmt))
                self._loops.append(
                    LoopIR(
                        header_id=hdr_bb.id,
                        body_ids=body_ids,
                        exit_id=exit_bb.id,
                        node_id=id(stmt),
                        kind="while" if isinstance(stmt, ast.While) else "for",
                        modified_vars=mod_vars,
                        decreases=tuple(c.expr for c in anns.decreases) if anns else (),
                        invariants=tuple(c.expr for c in anns.invariants) if anns else (),
                        location=loc,
                    )
                )
                cur_bb = exit_bb
                cur_env = hdr_env
            elif isinstance(stmt, ast.Expr):
                self._emit_expr_ghosts(stmt.value, cur_bb)
                cur_bb.instrs.append(ExprInstr(expr=stmt.value, location=loc))
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    self._emit_expr_ghosts(item.context_expr, cur_bb)
                cur_bb, cur_env = self._lower_stmts(stmt.body, cur_bb, cur_env, loop_targets)
            elif isinstance(stmt, ast.Try):
                cur_bb, cur_env = self._lower_stmts(stmt.body, cur_bb, cur_env, loop_targets)
                if stmt.finalbody and not cur_bb.is_terminated():
                    cur_bb, cur_env = self._lower_stmts(
                        stmt.finalbody, cur_bb, cur_env, loop_targets
                    )

        return (cur_bb, cur_env)

    def build(self) -> SSACFG:
        entry = self._new_block("entry")
        # Account for base activation frame bytes on function entry.
        entry.instrs.append(
            GhostAlloc(
                kind="frame",
                base_bytes=self.mem.base_frame_bytes,
                per_item_bytes=0,
                count_expr=None,
                location=self.fn.location,
            )
        )
        init_env: dict[str, SSAVar] = {}
        for pname, ptype in self.param_types.items():
            init_env[pname] = self._fresh_var(pname, ptype)

        end_bb, _ = self._lower_stmts(self.fn.node.body, entry, init_env)
        if not end_bb.is_terminated():
            end_bb.instrs.append(ReturnInstr(value=None, location=self.fn.location))

        frozen_blocks = {
            bid: BasicBlock(
                id=bid,
                label=bb.label,
                instrs=tuple(bb.instrs),
                preds=tuple(bb.preds),
                succs=tuple(bb.succs),
            )
            for bid, bb in self._blocks.items()
        }
        return SSACFG(
            function=self.fn,
            param_types=dict(self.param_types),
            return_type=self.return_type,
            blocks=frozen_blocks,
            entry_id=entry.id,
            loops=tuple(self._loops),
        )


def _expr_var_names(node: ast.AST) -> tuple[str, ...]:
    names: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            if sub.id not in names:
                names.append(sub.id)
    return tuple(names)
