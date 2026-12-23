# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Compile a per-thread JAX function to a CUDA kernel with Mosaic GPU.

:func:`gpu_map` runs ``fn(i, *args, *inout)`` on one GPU thread for each ``i``
in ``range(n)``. ``fn`` is plain JAX for one thread. It reads arrays by index,
loops with ``lax`` control flow and writes its own elements of an ``inout``
array with ``out.at[k].set(v)``. It returns the ``inout`` arrays. The writes
are not atomic, and ``fn`` must not use an array again after it wrote to it
under the old name.

The function is traced with ``jax.make_jaxpr``, and each equation of the trace
becomes scalar MLIR. An equation with no rule here gives ``None``, so that the
caller can use pure JAX.
"""

# The MLIR dialect stubs of jaxlib do not match the builders that they describe.
# mypy: disable-error-code="arg-type, assignment, attr-defined, call-arg, call-overload, no-untyped-call, union-attr"

from __future__ import annotations

import functools
import itertools
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.interpreters.mlir import make_ir_context
from jax.custom_batching import custom_vmap
from jax.experimental.mosaic.gpu import as_gpu_kernel
from jax.experimental.mosaic.gpu import utils as mgpu
from jax.extend.core import Literal, Var
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu, llvm, scf
from jaxlib.mlir.dialects import math as mm

__all__ = ["Unsupported", "gpu_map"]

_BLOCK = 512  # fewer, larger blocks share more of the particle data in cache
_MAX_REG = 64  # Largest array that a thread holds in registers.
_MAX_UNROLL = 64  # Longest ``scan`` with stacked outputs.


class Unsupported(Exception):
    """A traced equation has no GPU rule."""


@dataclass(frozen=True)
class _Reg:
    """A small array in registers: one MLIR scalar for each element."""

    dtype: Any
    lanes: np.ndarray

    @property
    def shape(self) -> tuple[int, ...]:
        return self.lanes.shape


@dataclass(frozen=True, eq=False)
class _Mem:
    """A strided view of a kernel argument in device memory."""

    ptr: Any
    dtype: Any
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: Any  # int, or an i64 value
    writable: bool  # True for an ``inout`` argument.


def _reg(shape: tuple[int, ...], dtype: Any, elems: list[Any]) -> _Reg:
    if len(elems) > _MAX_REG:
        raise Unsupported(f"array of shape {shape} is too large for registers")
    lanes = np.empty(len(elems), dtype=object)
    lanes[:] = elems
    return _Reg(np.dtype(dtype), lanes.reshape(shape))


def _is_float(dtype: Any) -> bool:
    return bool(jnp.issubdtype(dtype, jnp.floating))


def _is_unsigned(dtype: Any) -> bool:
    return bool(jnp.issubdtype(dtype, jnp.unsignedinteger)) or dtype == bool


def _type(dtype: Any) -> ir.Type:
    d = np.dtype(dtype)
    if d == bool:
        return ir.IntegerType.get_signless(1)
    if d.kind in "iu":
        return ir.IntegerType.get_signless(8 * d.itemsize)
    if d == np.float32:
        return ir.F32Type.get()
    if d == np.float64:
        return ir.F64Type.get()
    raise Unsupported(f"dtype {dtype}")


def _const(x: Any, dtype: Any) -> Any:
    ty = _type(dtype)
    if _is_float(dtype):
        return arith.constant(ty, float(x))
    value, half = int(x), 1 << (8 * np.dtype(dtype).itemsize - 1)
    if value >= half:  # MLIR integers have no sign: give the signed bit pattern
        value -= 2 * half
    return arith.constant(ty, value)


def _const_reg(val: Any) -> _Reg:
    arr = np.asarray(val)
    dtype = jax.dtypes.canonicalize_dtype(arr.dtype)
    if arr.size > _MAX_REG:
        raise Unsupported("large constant")
    return _reg(arr.shape, dtype, [_const(x, dtype) for x in arr.ravel()])


def _cmp(kind: str, dtype: Any, a: Any, b: Any) -> Any:
    if _is_float(dtype):
        p = arith.CmpFPredicate
        # ``ne`` is true for NaN, each other comparison is false: as in XLA.
        pred = {"eq": p.OEQ, "ne": p.UNE, "lt": p.OLT, "le": p.OLE,
                "gt": p.OGT, "ge": p.OGE}[kind]  # fmt: skip
        return arith.cmpf(pred, a, b)
    q = arith.CmpIPredicate
    sign = "u" if _is_unsigned(dtype) else "s"
    name = kind if kind in ("eq", "ne") else sign + kind
    return arith.cmpi(getattr(q, name), a, b)


def _convert(v: Any, src: Any, dst: Any) -> Any:
    src, dst = np.dtype(src), np.dtype(dst)
    if src == dst:
        return v
    if dst == bool:
        return _cmp("ne", src, v, _const(0, src))
    ty = _type(dst)
    sf, df = _is_float(src), _is_float(dst)
    if sf and df:
        op = arith.extf if dst.itemsize > src.itemsize else arith.truncf
    elif sf:  # as in XLA: out of range saturates, and a NaN gives 0
        op = arith.fptoui if _is_unsigned(dst) else arith.fptosi
        nan = arith.cmpf(arith.CmpFPredicate.UNO, v, v)
        if dst.itemsize < 4:  # the GPU saturates at 32 and 64 bits only
            limits = np.iinfo(dst)
            v = arith.minimumf(v, _const(limits.max, src))
            v = arith.maximumf(v, _const(limits.min, src))
        return arith.select(nan, _const(0, dst), op(ty, v))
    elif df:
        op = arith.uitofp if _is_unsigned(src) else arith.sitofp
    else:
        bits_src = 1 if src == bool else 8 * src.itemsize
        bits_dst = 8 * dst.itemsize
        if bits_src == bits_dst:
            return v
        if bits_dst < bits_src:
            op = arith.trunci
        else:
            op = arith.extui if _is_unsigned(src) else arith.extsi
    return op(ty, v)


_FLOAT_UNARY: dict[str, Callable[..., Any]] = {
    "sqrt": mm.sqrt, "rsqrt": mm.rsqrt, "cbrt": mm.cbrt, "exp": mm.exp,
    "exp2": mm.exp2, "expm1": mm.expm1, "log": mm.log, "log1p": mm.log1p,
    "sin": mm.sin, "cos": mm.cos, "tan": mm.tan, "asin": mm.asin,
    "acos": mm.acos, "atan": mm.atan, "sinh": mm.sinh, "cosh": mm.cosh,
    "tanh": mm.tanh, "asinh": mm.asinh, "acosh": mm.acosh, "atanh": mm.atanh,
    "erf": mm.erf, "erfc": mm.erfc, "floor": mm.floor, "ceil": mm.ceil,
}  # fmt: skip


def _int_pow(x: Any, y: int, dtype: Any) -> Any:
    mul = arith.mulf if _is_float(dtype) else arith.muli
    res, base, exp = _const(1, dtype), x, abs(y)
    first = True
    while exp:
        if exp & 1:
            res, first = (base if first else mul(res, base)), False
        exp >>= 1
        if exp:
            base = mul(base, base)
    return arith.divf(_const(1, dtype), res) if y < 0 else res


def _libdevice(symbol: str, operands: list[Any]) -> Any:
    """Call a binary function of libdevice, which XLA links to each kernel."""
    ty = operands[0].type
    module = ir.InsertionPoint.current.block.owner
    while module.name != "builtin.module":
        module = module.parent
    if symbol not in ir.SymbolTable(module):
        signature = ir.Type.parse(f"!llvm.func<{ty} ({ty}, {ty})>")
        with ir.InsertionPoint.at_block_begin(module.regions[0].blocks[0]):
            llvm.LLVMFuncOp(symbol, ir.TypeAttr.get(signature))
    return ir.Operation.create(
        "llvm.call",
        results=[ty],
        operands=operands,
        attributes={
            "callee": ir.FlatSymbolRefAttr.get(symbol),
            "operandSegmentSizes": ir.DenseI32ArrayAttr.get([len(operands), 0]),
            "op_bundle_sizes": ir.DenseI32ArrayAttr.get([]),
        },
        loc=ir.Location.file("jaxdem", 1, 1),  # LLVM refuses a call without one
        ip=ir.InsertionPoint.current,
    ).results[0]


def _scalar_op(
    name: str, params: dict[str, Any], dtypes: list[Any], out: Any, v: list[Any]
) -> Any:
    """Apply the elementwise primitive ``name`` to one scalar of each operand."""
    d = dtypes[0]
    flt = _is_float(d)
    if name in _FLOAT_UNARY:
        return _FLOAT_UNARY[name](v[0])
    if name in ("eq", "ne", "lt", "le", "gt", "ge"):
        return _cmp(name, d, v[0], v[1])
    if name in ("add", "mul", "sub"):
        if d == bool:
            return (arith.ori if name == "add" else arith.andi)(v[0], v[1])
        return getattr(arith, name + ("f" if flt else "i"))(v[0], v[1])
    if name == "div":
        op = arith.divf if flt else arith.divui if _is_unsigned(d) else arith.divsi
        return op(v[0], v[1])
    if name == "rem":
        if flt:  # NVPTX has no ``frem``
            return _libdevice("__nv_fmodf" if d == np.float32 else "__nv_fmod", v)
        return (arith.remui if _is_unsigned(d) else arith.remsi)(v[0], v[1])
    if name in ("max", "min"):
        if flt:
            suffix = "imumf"
        else:
            suffix = "ui" if _is_unsigned(d) else "si"
        return getattr(arith, name + suffix)(v[0], v[1])
    if name == "clamp":  # clamp(lo, x, hi)
        lo, x, hi = v
        high = "maximumf" if flt else "maxui" if _is_unsigned(d) else "maxsi"
        low = "minimumf" if flt else "minui" if _is_unsigned(d) else "minsi"
        return getattr(arith, low)(getattr(arith, high)(lo, x), hi)
    if name == "neg":
        return arith.negf(v[0]) if flt else arith.subi(_const(0, d), v[0])
    if name == "abs":
        return mm.absf(v[0]) if flt else mm.absi(v[0])
    if name == "sign":
        zero, one = _const(0, d), _const(1, d)
        minus = arith.negf(one) if flt else _const(-1, d)
        # A zero and a NaN keep their value, as in XLA.
        pos = arith.select(_cmp("gt", d, v[0], zero), one, v[0])
        return arith.select(_cmp("lt", d, v[0], zero), minus, pos)
    if name in ("and", "or", "xor"):
        op = {"and": arith.andi, "or": arith.ori, "xor": arith.xori}[name]
        return op(v[0], v[1])
    if name == "not":
        return arith.xori(v[0], _const(1 if d == bool else -1, d))
    if name == "shift_left":
        return arith.shli(v[0], v[1])
    if name == "shift_right_arithmetic":
        return arith.shrsi(v[0], v[1])
    if name == "shift_right_logical":
        return arith.shrui(v[0], v[1])
    if name == "polynomial" and flt:  # (x, a0, ..., aN), by Horner's rule
        acc = v[-1]
        for a in v[-2:0:-1]:
            acc = mm.fma(acc, v[0], a)
        return acc
    if name == "logistic":
        one = _const(1, d)
        return arith.divf(one, arith.addf(one, mm.exp(arith.negf(v[0]))))
    if name == "atan2":
        return mm.atan2(v[0], v[1])
    if name == "pow":
        return mm.powf(v[0], _convert(v[1], dtypes[1], d))
    if name == "integer_pow":
        return _int_pow(v[0], int(params["y"]), d)
    if name == "square":
        return (arith.mulf if flt else arith.muli)(v[0], v[0])
    if name == "is_finite":
        return mm.isfinite(v[0])
    if name == "round":
        away = params.get("rounding_method") == jax.lax.RoundingMethod.AWAY_FROM_ZERO
        return (mm.round if away else mm.roundeven)(v[0])
    if name == "convert_element_type":
        return _convert(v[0], d, out)
    if name == "bitcast_convert_type":
        return arith.bitcast(_type(out), v[0])
    if name == "select_n":
        if len(v) == 3:
            return arith.select(_convert(v[0], d, bool), v[2], v[1])
        acc = v[1]
        for k in range(1, len(v) - 1):
            acc = arith.select(_cmp("eq", d, v[0], _const(k, d)), v[1 + k], acc)
        return acc
    raise Unsupported(f"primitive {name}")


def _binary(name: str, dtype: Any, a: Any, b: Any) -> Any:
    return _scalar_op(name, {}, [dtype, dtype], dtype, [a, b])


_ELEMENTWISE = frozenset(_FLOAT_UNARY) | {
    "eq", "ne", "lt", "le", "gt", "ge", "add", "mul", "sub", "div", "rem",
    "max", "min", "clamp", "neg", "abs", "sign", "and", "or", "xor", "not",
    "shift_left", "shift_right_arithmetic", "shift_right_logical", "atan2",
    "pow", "integer_pow", "square", "is_finite", "round",
    "convert_element_type", "bitcast_convert_type", "select_n", "logistic", "polynomial",
}  # fmt: skip

_REDUCE = {
    "reduce_sum": "add", "reduce_prod": "mul", "reduce_max": "max",
    "reduce_min": "min", "reduce_and": "and", "reduce_or": "or",
}  # fmt: skip

_SCATTER = {
    "scatter": None, "scatter-add": "add", "scatter-mul": "mul",
    "scatter-min": "min", "scatter-max": "max",
}  # fmt: skip


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------


def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    out = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        out[d] = out[d + 1] * shape[d + 1]
    return tuple(out)


def _address(offset: Any, coords: Any, strides: tuple[int, ...]) -> Any:
    """``offset + sum(coords * strides)``: an int, or an i64 value."""
    static = offset if isinstance(offset, int) else 0
    dyn = None if isinstance(offset, int) else offset
    i64 = ir.IntegerType.get_signless(64)
    for c, s in zip(coords, strides, strict=True):
        if s == 0:
            continue
        if isinstance(c, int):
            static += c * s
            continue
        v = c if ir.IntegerType(c.type).width == 64 else arith.extsi(i64, c)
        if s != 1:
            v = arith.muli(v, arith.constant(i64, s))
        dyn = v if dyn is None else arith.addi(dyn, v)
    if dyn is None:
        return static
    return arith.addi(dyn, arith.constant(i64, static)) if static else dyn


def _element_ptr(mem: _Mem, address: Any) -> tuple[Any, ir.Type]:
    elem = ir.IntegerType.get_signless(8) if mem.dtype == bool else _type(mem.dtype)
    if isinstance(address, int):
        address = arith.constant(ir.IntegerType.get_signless(64), address)
    return mgpu.getelementptr(mem.ptr, [address], elem), elem


def _load(mem: _Mem, address: Any) -> Any:
    ptr, elem = _element_ptr(mem, address)
    # An invariant load uses the read-only data path of the GPU (``ld.global.nc``).
    v = llvm.load(elem, ptr, invariant=None if mem.writable else True)
    return _cmp("ne", np.int8, v, _const(0, np.int8)) if mem.dtype == bool else v


def _materialize(val: _Mem | _Reg) -> _Reg:
    if isinstance(val, _Reg):
        return val
    if math.prod(val.shape) > _MAX_REG:
        raise Unsupported(f"array of shape {val.shape} is too large for registers")
    elems = [
        _load(val, _address(val.offset, c, val.strides))
        for c in itertools.product(*map(range, val.shape))
    ]
    return _reg(val.shape, val.dtype, elems)


def _settle(view: _Mem) -> _Mem | _Reg:
    """Load a small indexed view at once, before a later write can change it."""
    return _materialize(view) if math.prod(view.shape) <= _MAX_REG else view


def _clip(v: Any, dtype: Any, hi: int) -> Any:
    lo = arith.maxsi(v, _const(0, dtype))
    return arith.minsi(lo, _const(max(hi, 0), dtype))


def _in_range(v: Any, dtype: Any, hi: int) -> Any:
    return arith.andi(
        _cmp("ge", dtype, v, _const(0, dtype)),
        _cmp("le", dtype, v, _const(hi, dtype)),
    )


def _index(r: _Reg) -> _Reg:
    """``r`` as int32 or int64: a ``uint8`` index of 200 must not read as -56."""
    if r.dtype in (np.int32, np.int64):
        return r
    elems = [_convert(v, r.dtype, np.int64) for v in r.lanes.ravel()]
    return _reg(r.shape, np.int64, elems)


def _shift(base: Any, step: int, dtype: Any) -> Any:
    """``base + step`` for a coordinate that is an int or a value."""
    if not step:
        return base
    if isinstance(base, int):
        return base + step
    return arith.addi(base, _const(step, dtype))


def _put(
    lanes: list[Any], address: Any, merge: Callable[[Any], Any], hit: Any = None
) -> None:
    """Set ``lanes[address]`` to ``merge(lanes[address])`` where ``hit``."""
    i64 = ir.IntegerType.get_signless(64)
    for k in range(len(lanes)):
        here = hit
        if not isinstance(address, int):
            eq = arith.cmpi(arith.CmpIPredicate.eq, address, arith.constant(i64, k))
            here = eq if hit is None else arith.andi(eq, hit)
        elif address != k:
            continue
        new = merge(lanes[k])
        lanes[k] = new if here is None else arith.select(here, new, lanes[k])


def _element(src: _Mem | _Reg, coords: list[Any]) -> Any:
    """Element of ``src`` at coordinates that can be values."""
    if isinstance(src, _Mem):
        return _load(src, _address(src.offset, coords, src.strides))
    address = _address(0, coords, _strides(src.shape))
    flat = list(src.lanes.ravel())
    if isinstance(address, int):
        return flat[address]
    i64 = ir.IntegerType.get_signless(64)
    acc = flat[0]
    for k in range(1, len(flat)):
        hit = arith.cmpi(arith.CmpIPredicate.eq, address, arith.constant(i64, k))
        acc = arith.select(hit, flat[k], acc)
    return acc


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------


def _gather(
    src: _Mem | _Reg, indices: _Reg, params: dict[str, Any], shape: tuple[int, ...]
) -> _Reg:
    dn = params["dimension_numbers"]
    sizes = tuple(params["slice_sizes"])
    op_batch = tuple(getattr(dn, "operand_batching_dims", ()))
    idx_batch = tuple(getattr(dn, "start_indices_batching_dims", ()))
    batch_dims = [d for d in range(len(shape)) if d not in dn.offset_dims]
    rest = [
        d
        for d in range(len(src.shape))
        if d not in dn.collapsed_slice_dims and d not in op_batch
    ]
    vec_dim = len(indices.shape) - 1
    fill = params.get("mode") == jax.lax.GatherScatterMode.FILL_OR_DROP

    if math.prod(shape) > _MAX_REG:
        raise Unsupported("large gather")
    out = []
    for coord in itertools.product(*map(range, shape)):
        batch = tuple(coord[d] for d in batch_dims)
        starts: list[Any] = [0] * len(src.shape)
        inside = None
        for ob, ib in zip(op_batch, idx_batch, strict=True):
            starts[ob] = batch[ib]
        for k, op_d in enumerate(dn.start_index_map):
            iv = indices.lanes[batch[:vec_dim] + (k,) + batch[vec_dim:]]
            hi = src.shape[op_d] - sizes[op_d]
            if fill:
                ok = _in_range(iv, indices.dtype, hi)
                inside = ok if inside is None else arith.andi(inside, ok)
            # Clamped in each mode: a load out of the array can stop the GPU.
            starts[op_d] = _clip(iv, indices.dtype, hi)
        for pos, op_d in enumerate(rest):
            step = coord[dn.offset_dims[pos]]
            starts[op_d] = _shift(starts[op_d], step, indices.dtype)
        elem = _element(src, starts)
        if inside is not None:
            elem = arith.select(inside, elem, _const(params["fill_value"], src.dtype))
        out.append(elem)
    return _reg(shape, src.dtype, out)


def _scatter(
    combine: str | None,
    operand: _Mem | _Reg,
    indices: _Reg,
    updates: _Reg,
    params: dict[str, Any],
) -> _Mem | _Reg:
    dn = params["dimension_numbers"]
    window_dims = tuple(dn.update_window_dims)
    op_batch = tuple(getattr(dn, "operand_batching_dims", ()))
    idx_batch = tuple(getattr(dn, "scatter_indices_batching_dims", ()))
    batch_dims = [d for d in range(len(updates.shape)) if d not in window_dims]
    rest = [
        d
        for d in range(len(operand.shape))
        if d not in dn.inserted_window_dims and d not in op_batch
    ]
    vec_dim = len(indices.shape) - 1
    clip = params.get("mode") == jax.lax.GatherScatterMode.CLIP
    window = [1] * len(operand.shape)
    for pos, op_d in enumerate(rest):
        window[op_d] = updates.shape[window_dims[pos]]

    # ``x.at[k].apply``, ``divide`` and ``power`` are a ``scatter`` with a function.
    # The other scatters have a name for it.
    update = params.get("update_jaxpr") if combine is None else None
    if isinstance(operand, _Mem) and not operand.writable:
        operand = _materialize(operand)  # ``x.at[k].set`` gives a new array
    lanes = None if isinstance(operand, _Mem) else list(operand.lanes.ravel())

    for coord in itertools.product(*map(range, updates.shape)):
        value = updates.lanes[coord]
        batch = tuple(coord[d] for d in batch_dims)
        where: list[Any] = [0] * len(operand.shape)
        inside = None
        for ob, ib in zip(op_batch, idx_batch, strict=True):
            where[ob] = batch[ib]
        for k, op_d in enumerate(dn.scatter_dims_to_operand_dims):
            iv = indices.lanes[batch[:vec_dim] + (k,) + batch[vec_dim:]]
            hi = operand.shape[op_d] - window[op_d]
            if clip:
                iv = _clip(iv, indices.dtype, hi)
            else:
                ok = _in_range(iv, indices.dtype, hi)
                inside = ok if inside is None else arith.andi(inside, ok)
            where[op_d] = iv
        for pos, op_d in enumerate(rest):
            step = coord[window_dims[pos]]
            where[op_d] = _shift(where[op_d], step, indices.dtype)

        def merged(old: Any) -> Any:
            d = updates.dtype
            if update is not None:
                consts = [_const_reg(c) for c in params["update_consts"]]
                pair = [_reg((), d, [old]), _reg((), d, [value])]
                return _run(update, consts, pair)[0].lanes.item()
            return value if combine is None else _binary(combine, d, old, value)

        if isinstance(operand, _Mem):

            def write() -> None:
                address = _address(operand.offset, where, operand.strides)
                replaces = combine is None and update is None
                old = None if replaces else _load(operand, address)
                new = merged(old)
                if operand.dtype == bool:
                    new = arith.extui(ir.IntegerType.get_signless(8), new)
                llvm.store(new, _element_ptr(operand, address)[0])

            if inside is None:
                write()
            else:
                op = scf.IfOp(inside)
                with ir.InsertionPoint(op.then_block):
                    write()
                    scf.YieldOp([])
        else:
            assert lanes is not None
            address = _address(0, where, _strides(operand.shape))
            _put(lanes, address, merged, inside)
    if lanes is None:
        return operand
    return _reg(operand.shape, operand.dtype, lanes)


# ---------------------------------------------------------------------------
# Interpreter
# ---------------------------------------------------------------------------


Env = dict[Any, Any]


def _run(jaxpr: Any, consts: list[Any], args: list[Any]) -> list[Any]:
    """Emit MLIR for ``jaxpr`` and return the values of its outputs."""
    env: Env = dict(zip(jaxpr.constvars, consts, strict=True))
    env.update(zip(jaxpr.invars, args, strict=True))

    def read(atom: Any) -> Any:
        return _const_reg(atom.val) if isinstance(atom, Literal) else env[atom]

    for eqn in jaxpr.eqns:
        outs = _equation(eqn, [read(a) for a in eqn.invars])
        env.update(zip(eqn.outvars, outs, strict=True))
    return [read(a) for a in jaxpr.outvars]


def _closed(closed: Any, args: list[Any]) -> list[Any]:
    return _run(closed.jaxpr, [_const_reg(c) for c in closed.consts], args)


# Loops and branches carry registers as MLIR values. An ``inout`` array goes by
# reference: the writes are in place, so it has no value to carry.


def _by_reference(val: Any) -> bool:
    return isinstance(val, _Mem) and val.writable


def _flatten(vals: list[Any]) -> list[Any]:
    return [x for v in vals if not _by_reference(v) for x in v.lanes.ravel()]


def _unflatten(like: list[Any], values: Any) -> list[Any]:
    it = iter(values)
    out = []
    for v in like:
        if _by_reference(v):
            out.append(v)
        else:
            out.append(_reg(v.shape, v.dtype, [next(it) for _ in range(v.lanes.size)]))
    return out


def _next_carry(carry: list[Any], new: list[Any]) -> list[Any]:
    for old, val in zip(carry, new, strict=True):
        if _by_reference(old) != _by_reference(val) or (
            _by_reference(old) and old is not val
        ):
            raise Unsupported("a loop must return the inout array that it got")
    return _flatten([v if _by_reference(v) else _materialize(v) for v in new])


def _carry(vals: list[Any]) -> list[Any]:
    return [v if _by_reference(v) else _materialize(v) for v in vals]


def _cond(eqn: Any, args: list[Any]) -> list[Any]:
    branches = eqn.params["branches"]
    index = _materialize(args[0])
    which = index.lanes.item()
    operands = args[1:]
    avals = [v.aval for v in eqn.outvars]
    # An output can be a register or an inout array. A large output is an inout
    # array. A small one gets result slots: zeros fill them for an inout array.
    slots = [a.size <= _MAX_REG for a in avals]
    types = [
        _type(a.dtype)
        for a, small in zip(avals, slots, strict=True)
        if small
        for _ in range(a.size)
    ]
    references: list[list[Any]] = []

    def emit(k: int) -> list[Any]:
        outs = _closed(branches[k], operands)
        yielded: list[Any] = []
        refs = []
        for val, aval, small in zip(outs, avals, slots, strict=True):
            if _by_reference(val):
                refs.append(val)
                if small:
                    yielded += [_const(0, aval.dtype)] * aval.size
            else:
                refs.append(None)
                yielded += list(_materialize(val).lanes.ravel())
        references.append(refs)
        return yielded

    def chain(k: int) -> list[Any]:
        if k == len(branches) - 1:
            return emit(k)
        here = _cmp("eq", index.dtype, which, _const(k, index.dtype))
        op = scf.IfOp(here, types, has_else=True)
        with ir.InsertionPoint(op.then_block):
            scf.YieldOp(emit(k))
        with ir.InsertionPoint(op.else_block):
            scf.YieldOp(chain(k + 1))
        return list(op.results)

    results = iter(chain(0))
    if any(
        any(a is not b for a, b in zip(refs, references[0], strict=True))
        for refs in references[1:]
    ):
        raise Unsupported("branches must return the same inout array")
    out = []
    for ref, aval, small in zip(references[0], avals, slots, strict=True):
        values = [next(results) for _ in range(aval.size)] if small else []
        out.append(ref if ref is not None else _reg(aval.shape, aval.dtype, values))
    return out


def _while(eqn: Any, args: list[Any]) -> list[Any]:
    nc, nb = eqn.params["cond_nconsts"], eqn.params["body_nconsts"]
    cond_consts, body_consts = args[:nc], args[nc : nc + nb]
    carry = _carry(args[nc + nb :])
    init = _flatten(carry)
    types = [v.type for v in init]
    op = scf.WhileOp(types, init)
    before = op.before.blocks.append(*types)
    after = op.after.blocks.append(*types)
    with ir.InsertionPoint(before):
        state = _unflatten(carry, before.arguments)
        (go,) = _closed(eqn.params["cond_jaxpr"], cond_consts + state)
        scf.ConditionOp(go.lanes.item(), list(before.arguments))
    with ir.InsertionPoint(after):
        state = _unflatten(carry, after.arguments)
        new = _closed(eqn.params["body_jaxpr"], body_consts + state)
        scf.YieldOp(_next_carry(carry, new))
    return _unflatten(carry, op.results)


def _row(x: _Mem | _Reg, k: Any) -> _Mem | _Reg:
    """``x[k]`` along the first axis, for a step ``k`` of a loop."""
    if isinstance(x, _Mem):
        offset = _address(x.offset, [k], x.strides[:1])
        return _settle(
            replace(x, shape=x.shape[1:], strides=x.strides[1:], offset=offset)
        )
    if isinstance(k, int):
        return _Reg(x.dtype, x.lanes[k : k + 1].reshape(x.shape[1:]))
    elems = [_element(x, [k, *c]) for c in itertools.product(*map(range, x.shape[1:]))]
    return _reg(x.shape[1:], x.dtype, elems)


def _scan(eqn: Any, args: list[Any]) -> list[Any]:
    p = eqn.params
    length, reverse = int(p["length"]), bool(p.get("reverse", False))
    if "num_consts" in p:
        nc, nk = int(p["num_consts"]), int(p["num_carry"])
    else:
        consts_ft, carry_ft, _ = p["ft_in"].elts
        nc, nk = len(consts_ft), len(carry_ft)
    consts, carry, xs = args[:nc], _carry(args[nc : nc + nk]), args[nc + nk :]
    ys_avals = [v.aval for v in eqn.outvars[nk:]]

    if ys_avals:  # Unroll: the outputs of each step go into registers.
        if length > _MAX_UNROLL:
            raise Unsupported("long scan with stacked outputs")
        ys: list[list[_Reg]] = [[] for _ in ys_avals]
        steps = range(length)[::-1] if reverse else range(length)
        for k in steps:
            outs = _closed(p["jaxpr"], consts + carry + [_row(x, k) for x in xs])
            carry = _carry(outs[:nk])
            for y, out in zip(ys, outs[nk:], strict=True):
                y.append(_materialize(out))
        stacked = []
        for y, aval in zip(ys, ys_avals, strict=True):
            rows = y[::-1] if reverse else y
            elems = [e for r in rows for e in r.lanes.ravel()]
            stacked.append(_reg(aval.shape, aval.dtype, elems))
        return carry + stacked

    i32 = ir.IntegerType.get_signless(32)
    init = _flatten(carry)
    op = scf.ForOp(
        arith.constant(i32, 0),
        arith.constant(i32, length),
        arith.constant(i32, 1),
        init,
    )
    with ir.InsertionPoint(op.body):
        k = op.induction_variable
        if reverse:
            k = arith.subi(arith.constant(i32, length - 1), k)
        state = _unflatten(carry, op.inner_iter_args)
        outs = _closed(p["jaxpr"], consts + state + [_row(x, k) for x in xs])
        scf.YieldOp(_next_carry(carry, outs))
    return _unflatten(carry, op.results)


def _equation(eqn: Any, args: list[Any]) -> list[Any]:
    name = eqn.primitive.name
    params = eqn.params
    avals = [v.aval for v in eqn.outvars]

    if name in _ELEMENTWISE:
        regs = [_materialize(a) for a in args]
        shape, dtype = avals[0].shape, avals[0].dtype
        if math.prod(shape) > _MAX_REG:
            raise Unsupported(f"{name} on an array of shape {shape}")
        flat = [b.ravel() for b in np.broadcast_arrays(*(r.lanes for r in regs))]
        dtypes = [r.dtype for r in regs]
        elems = [
            _scalar_op(name, params, dtypes, np.dtype(dtype), [f[k] for f in flat])
            for k in range(math.prod(shape))
        ]
        return [_reg(shape, dtype, elems)]

    if name in ("jit", "pjit", "custom_jvp_call", "custom_vjp_call"):
        return _closed(params.get("jaxpr") or params["call_jaxpr"], args)
    if name == "cond":
        return _cond(eqn, args)
    if name == "while":
        return _while(eqn, args)
    if name == "scan":
        return _scan(eqn, args)
    if name == "call_hi_primitive":
        prim = params.get("_prim")
        expand = getattr(prim, "expand", None)
        if expand is None:
            raise Unsupported(f"primitive {prim}")
        sample = [jax.ShapeDtypeStruct(a.aval.shape, a.aval.dtype) for a in eqn.invars]
        tree = getattr(prim, "in_tree", None)
        if tree is None:
            sub = jax.make_jaxpr(expand)(*sample)
        else:
            sub = jax.make_jaxpr(
                lambda *flat: expand(*jax.tree_util.tree_unflatten(tree, flat))
            )(*sample)
        return _closed(sub, args)
    if name in ("stop_gradient", "copy"):
        return [args[0]]

    shape, dtype = avals[0].shape, avals[0].dtype

    if name == "slice":
        a = args[0]
        starts, limits = params["start_indices"], params["limit_indices"]
        steps = params.get("strides") or (1,) * len(starts)
        if isinstance(a, _Mem):
            offset = _address(a.offset, list(starts), a.strides)
            strides = tuple(s * t for s, t in zip(a.strides, steps, strict=True))
            return [_settle(replace(a, shape=shape, strides=strides, offset=offset))]
        index = tuple(map(slice, starts, limits, steps))
        return [_Reg(a.dtype, a.lanes[index])]
    if name == "squeeze":
        a, dims = args[0], tuple(params["dimensions"])
        if isinstance(a, _Mem):
            strides = tuple(s for d, s in enumerate(a.strides) if d not in dims)
            return [_settle(replace(a, shape=shape, strides=strides))]
        return [_Reg(a.dtype, a.lanes.reshape(shape))]
    if name == "transpose":
        a, perm = args[0], tuple(params["permutation"])
        if isinstance(a, _Mem):
            strides = tuple(a.strides[i] for i in perm)
            return [_settle(replace(a, shape=shape, strides=strides))]
        return [_Reg(a.dtype, np.transpose(a.lanes, perm))]
    if name == "broadcast_in_dim":
        a, dims = args[0], tuple(params["broadcast_dimensions"])
        if isinstance(a, _Mem) and math.prod(shape) > _MAX_REG:
            wide = [0] * len(shape)
            for src_d, dst_d in enumerate(dims):
                if a.shape[src_d] == shape[dst_d]:
                    wide[dst_d] = a.strides[src_d]
            return [replace(a, shape=shape, strides=tuple(wide))]
        r = _materialize(a)
        expanded = [1] * len(shape)
        for src_d, dst_d in enumerate(dims):
            expanded[dst_d] = r.shape[src_d]
        lanes = np.broadcast_to(r.lanes.reshape(expanded), shape)
        return [_Reg(r.dtype, lanes)]
    if name == "reshape":
        a, order = args[0], params.get("dimensions")
        if isinstance(a, _Mem) and math.prod(shape) > _MAX_REG:
            if order is not None or a.strides != _strides(a.shape):
                raise Unsupported("reshape of a large strided array")
            return [replace(a, shape=shape, strides=_strides(shape))]
        r = _materialize(a)
        lanes = r.lanes if order is None else np.transpose(r.lanes, tuple(order))
        return [_Reg(r.dtype, lanes.reshape(shape))]
    if name in ("concatenate", "stack"):
        lanes = [_materialize(a).lanes for a in args]
        axis = params["dimension" if name == "concatenate" else "axis"]
        join = np.concatenate if name == "concatenate" else np.stack
        out = join(lanes, axis=int(axis))
        return [_reg(out.shape, dtype, list(out.ravel()))]
    if name == "rev":
        r = _materialize(args[0])
        return [_Reg(r.dtype, np.flip(r.lanes, axis=tuple(params["dimensions"])))]
    if name == "pad":
        r, fill = _materialize(args[0]), _materialize(args[1]).lanes.item()
        out = np.full(shape, fill, dtype=object)
        src, dst = [], []
        for d, (lo, _, interior) in enumerate(params["padding_config"]):
            step = interior + 1
            first = max(0, (-lo + step - 1) // step) if lo < 0 else 0
            at = lo + first * step
            count = max(0, min(r.shape[d] - first, (shape[d] - at + step - 1) // step))
            src.append(slice(first, first + count))
            dst.append(slice(at, at + count * step, step))
        if all(s.stop > s.start for s in src):
            out[tuple(dst)] = r.lanes[tuple(src)]
        return [_reg(shape, r.dtype, list(out.ravel()))]
    if name == "iota":
        axis = int(params["dimension"])
        coords = itertools.product(*map(range, params["shape"]))
        return [_reg(shape, dtype, [_const(c[axis], dtype) for c in coords])]
    if name in ("dynamic_slice", "dynamic_update_slice"):
        update = None if name == "dynamic_slice" else _materialize(args[1])
        src = args[0] if update is None else _materialize(args[0])
        sizes = tuple(params["slice_sizes"]) if update is None else update.shape
        indices = [_index(_materialize(a)) for a in args[1 if update is None else 2 :]]
        starts = [
            _clip(r.lanes.item(), r.dtype, src.shape[d] - sizes[d])
            for d, r in enumerate(indices)
        ]
        lanes = [] if update is None else list(src.lanes.ravel())
        for loc in itertools.product(*map(range, sizes)):
            coords = [
                _shift(s, step, r.dtype)
                for s, step, r in zip(starts, loc, indices, strict=True)
            ]
            if update is None:
                lanes.append(_element(src, coords))
            else:
                address = _address(0, coords, _strides(src.shape))
                _put(lanes, address, lambda _: update.lanes[loc])
        return [_reg(shape, dtype, lanes)]
    if name == "gather":
        return [_gather(args[0], _index(_materialize(args[1])), params, shape)]
    if name in _SCATTER:
        return [
            _scatter(
                _SCATTER[name],
                args[0],
                _index(_materialize(args[1])),
                _materialize(args[2]),
                params,
            )
        ]
    if name in _REDUCE:
        r = _materialize(args[0])
        axes = tuple(sorted(params["axes"]))
        width = math.prod(r.shape[a] for a in axes)
        rows = np.moveaxis(r.lanes, axes, range(-len(axes), 0)).reshape(
            math.prod(shape), width
        )
        join = functools.partial(_binary, _REDUCE[name], r.dtype)
        empty = {"reduce_sum": 0, "reduce_prod": 1, "reduce_and": 1, "reduce_or": 0}
        elems = [
            functools.reduce(join, row) if len(row) else _const(empty[name], r.dtype)
            for row in rows
        ]
        return [_reg(shape, dtype, elems)]
    if name in ("argmax", "argmin"):
        r = _materialize(args[0])
        rows = np.moveaxis(r.lanes, int(params["axes"][0]), -1).reshape(
            math.prod(shape), -1
        )
        better = "gt" if name == "argmax" else "lt"
        elems = []
        for row in rows:
            best, at = row[0], _const(0, dtype)
            for k in range(1, len(row)):
                win = _cmp(better, r.dtype, row[k], best)
                if _is_float(r.dtype):  # the first NaN wins, as in XLA
                    nan = _cmp("ne", r.dtype, row[k], row[k])
                    real = _cmp("eq", r.dtype, best, best)
                    win = arith.andi(arith.ori(win, nan), real)
                best = arith.select(win, row[k], best)
                at = arith.select(win, _const(k, dtype), at)
            elems.append(at)
        return [_reg(shape, dtype, elems)]
    if name == "dot_general":
        lhs, rhs = _materialize(args[0]), _materialize(args[1])
        (lc, rc), (lb, rb) = params["dimension_numbers"]
        lf = [d for d in range(len(lhs.shape)) if d not in lc and d not in lb]
        rf = [d for d in range(len(rhs.shape)) if d not in rc and d not in rb]
        nb = math.prod(lhs.shape[d] for d in lb)
        nk = math.prod(lhs.shape[d] for d in lc)
        left = np.transpose(lhs.lanes, (*lb, *lf, *lc)).reshape(
            nb, math.prod(lhs.shape[d] for d in lf), nk
        )
        right = np.transpose(rhs.lanes, (*rb, *rf, *rc)).reshape(
            nb, math.prod(rhs.shape[d] for d in rf), nk
        )
        out_dtype = np.dtype(dtype)
        elems = []
        for b, i, j in np.ndindex(left.shape[0], left.shape[1], right.shape[1]):
            acc = None
            for k in range(nk):
                x = _convert(left[b, i, k], lhs.dtype, out_dtype)
                y = _convert(right[b, j, k], rhs.dtype, out_dtype)
                term = _binary("mul", out_dtype, x, y)
                acc = term if acc is None else _binary("add", out_dtype, acc, term)
            elems.append(_const(0, out_dtype) if acc is None else acc)
        return [_reg(shape, dtype, elems)]

    raise Unsupported(f"primitive {name}")


# ---------------------------------------------------------------------------
# Trace and launch
# ---------------------------------------------------------------------------


def _used(jaxpr: Any) -> tuple[list[Any], set[Any]]:
    """The equations that the outputs need, and the variables that they read."""
    live = {v for v in jaxpr.outvars if isinstance(v, Var)}
    kept = []
    for eqn in reversed(jaxpr.eqns):
        if any(v in live for v in eqn.outvars):
            kept.append(eqn)
            live.update(a for a in eqn.invars if isinstance(a, Var))
    return kept[::-1], live


def gpu_map(
    fn: Callable[..., Any],
    n: int,
    *args: Any,
    inout: tuple[Any, ...],
    name: str,
    block: int = _BLOCK,
) -> Callable[[], tuple[Any, ...]] | None:
    """Prepare ``fn(i, *args, *inout)`` for ``i in range(n)`` on the GPU.

    Returns a function that launches the kernel and returns the new ``inout``
    arrays, or ``None`` when ``fn`` has no GPU form. Batched arrays under
    ``jax.vmap`` give one kernel with a grid axis for the batch.
    """
    sample = jax.ShapeDtypeStruct((), jax.dtypes.canonicalize_dtype(jnp.int_))
    try:
        closed = jax.make_jaxpr(fn)(sample, *args, *inout)
    except Exception:  # The pure-JAX path then raises the error of the law.
        return None
    jaxpr = closed.jaxpr
    leaves = jax.tree_util.tree_leaves((args, inout))
    inout_leaves = jax.tree_util.tree_leaves(inout)
    n_in = len(leaves) - len(inout_leaves)
    if len(jaxpr.invars) != 1 + len(leaves) or len(jaxpr.outvars) != len(inout_leaves):
        raise ValueError("fn must return exactly its inout arrays")
    eqns, live = _used(jaxpr)
    jaxpr = jaxpr.replace(eqns=eqns)

    # Kernel arguments: the closed-over arrays, the inputs that the trace
    # reads, and each inout array.
    arrays: list[Any] = []
    sources: list[tuple[str, int]] = []
    inline: dict[int, Any] = {}
    for k, (var, val) in enumerate(zip(jaxpr.constvars, closed.consts, strict=True)):
        if var not in live:
            continue
        if not isinstance(val, jax.core.Tracer) and np.size(val) <= _MAX_REG:
            inline[k] = np.asarray(val)
        else:
            arrays.append(val)
            sources.append(("const", k))
    for k, (var, val) in enumerate(
        zip(jaxpr.invars[1 : 1 + n_in], leaves[:n_in], strict=True)
    ):
        if var in live:
            arrays.append(val)
            sources.append(("in", k))
    n_read = len(arrays)
    arrays = [jnp.asarray(a) for a in (*arrays, *inout_leaves)]
    shapes = [a.shape for a in arrays]  # what ``fn`` sees
    dtypes = [a.dtype for a in arrays]
    buffers = [a.astype(jnp.int8) if a.dtype == bool else a for a in arrays]
    # A zero-size array has no buffer: one element stands for it.
    buffers = [a if a.size else jnp.zeros((1,), a.dtype) for a in buffers]
    blocks = max(-(-n // block), 1)

    def build(specs: list[Any], batched: tuple[bool, ...], batch: int) -> Any:
        def body(ctx: Any, *refs: Any) -> None:
            *refs, _ = refs
            i32 = ir.IntegerType.get_signless(32)
            dim = gpu.Dimension
            part, row = arith.index_cast(i32, gpu.block_id(dim.x)), None
            if batch:  # one grid axis for all: the others end at 65535 blocks
                parts = arith.constant(i32, blocks)
                part, row = arith.remui(part, parts), arith.divui(part, parts)
            i = arith.addi(
                arith.muli(part, arith.constant(i32, block)),
                arith.index_cast(i32, gpu.thread_id(dim.x)),
            )
            mems = []
            for k, (ref, is_b) in enumerate(zip(refs, batched, strict=True)):
                offset: Any = 0
                if is_b:  # skip the rows of the batch before this one
                    offset = _address(0, [row], (buffers[k].size,))
                mems.append(
                    _Mem(
                        mgpu.memref_ptr(ref),
                        dtypes[k],
                        shapes[k],
                        _strides(shapes[k]),
                        offset,
                        k >= n_read,
                    )
                )
            consts: list[Any] = [None] * len(jaxpr.constvars)
            inputs: list[Any] = [None] * n_in
            for (kind, k), mem in zip(sources, mems[:n_read], strict=True):
                value = _materialize(mem) if not mem.shape else mem
                (consts if kind == "const" else inputs)[k] = value
            for k, val in inline.items():
                consts[k] = _const_reg(val)
            carried = mems[n_read:]
            index = _reg((), sample.dtype, [_convert(i, np.int32, sample.dtype)])

            guard = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, i, arith.constant(i32, n))
            )
            with ir.InsertionPoint(guard.then_block):
                outs = _run(jaxpr, consts, [index, *inputs, *carried])
                for out, mem in zip(outs, carried, strict=True):
                    if out is not mem:
                        raise Unsupported("fn must update its inout arrays in place")
                scf.YieldOp([])

        grid = (blocks * (batch or 1), 1, 1)
        with make_ir_context(), ir.Location.unknown():
            return as_gpu_kernel(
                body,
                grid,
                (block, 1, 1),
                in_shape=tuple(specs[:n_read]),
                out_shape=(),
                smem_scratch_shape=(),
                inout_shape=tuple(specs[n_read:]),
                kernel_name=name,
            )

    def shape_of(a: Any) -> Any:
        return jax.ShapeDtypeStruct(a.shape, a.dtype)

    try:
        single = build([shape_of(a) for a in buffers], (False,) * len(buffers), 0)
    except Unsupported:
        return None
    except Exception as exc:
        # An error of this module is no error of the force law: pure JAX runs
        # each law that traces. The warning keeps the lost kernel visible.
        warnings.warn(
            f"No GPU kernel for {name}: {type(exc).__name__}: "
            f"{str(exc).partition(chr(10))[0]}. The pure-JAX path runs in its place.",
            RuntimeWarning,
        )
        return None

    def launcher(kernel: Any, lead: tuple[int, ...], batched: tuple[bool, ...]) -> Any:
        """``kernel``, whose ``batched`` arrays have the leading ``lead`` axes.

        Each level of ``jax.vmap`` adds one axis and builds the next launcher.
        """

        @custom_vmap
        def launch(*kargs: Any) -> Any:
            return tuple(kernel(*kargs))

        @launch.def_vmap
        def launch_batched(size: int, in_batched: Any, *kargs: Any) -> Any:
            dims = (size, *lead)
            full, is_batched = list(kargs), []
            for k, (a, new, old) in enumerate(
                zip(kargs, in_batched, batched, strict=True)
            ):
                # Each batch entry needs its own copy of an inout array.
                is_batched.append(bool(new) or old or k >= n_read)
                if is_batched[k]:
                    if new and not old:
                        a = jnp.expand_dims(a, tuple(range(1, len(dims))))
                    full[k] = jnp.broadcast_to(a, (*dims, *buffers[k].shape))
            flags = tuple(is_batched)
            if not math.prod(dims):  # a batch of zero: nothing to launch
                return tuple(full[n_read:]), (True,) * len(full[n_read:])
            inner = build([shape_of(a) for a in full], flags, math.prod(dims))
            out = launcher(inner, dims, flags)(*full)
            return out, (True,) * len(out)

        return launch

    launch = launcher(single, (), (False,) * len(buffers))

    def run() -> tuple[Any, ...]:
        out = launch(*buffers)
        return tuple(
            a if not a.size else o.astype(bool) if a.dtype == bool else o
            for o, a in zip(out, arrays[n_read:], strict=True)
        )

    return run
