#!/usr/bin/env python3
"""
PyTorch FX & zero-dependency callable tensor frontend for `fpexp`.

Traces elementwise, reduction, normalization, rotary-embedding, and Softmax
computations directly from Python functions or `torch.fx.GraphModule`s into
exact `fpexp` symbolic expressions and verifies equivalence modulo Cunningham
prime chains—without hand-writing formula strings.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import operator
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

try:
    from .exp_ring import equivalent
except ImportError:
    from exp_ring import equivalent


ScalarLike = Union["SymScalar", int, float, Fraction]


def _const_str(v: Union[int, float, Fraction]) -> str:
    if isinstance(v, bool):
        raise TypeError("Boolean literals are not supported in SymScalar")
    if isinstance(v, int):
        return str(v)
    if isinstance(v, Fraction):
        return str(v.numerator) if v.denominator == 1 else f"({v.numerator}/{v.denominator})"
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError(f"Non-finite float constant: {v}")
        q = Fraction(str(v))
        return str(q.numerator) if q.denominator == 1 else f"({q.numerator}/{q.denominator})"
    raise TypeError(f"Unsupported scalar type: {type(v).__name__}")


def _as_scalar(v: ScalarLike) -> "SymScalar":
    return v if isinstance(v, SymScalar) else SymScalar(_const_str(v))


class SymScalar:
    """Lightweight symbolic scalar that records an exact `fpexp` expression string."""

    __slots__ = ("expr",)

    def __init__(self, expr: str) -> None:
        self.expr = expr

    def __repr__(self) -> str:
        return f"SymScalar({self.expr!r})"

    def __neg__(self) -> "SymScalar":
        return SymScalar(f"(-({self.expr}))")

    def __pos__(self) -> "SymScalar":
        return self

    def __add__(self, other: ScalarLike) -> "SymScalar":
        o = _as_scalar(other)
        return SymScalar(f"({self.expr} + {o.expr})")

    def __radd__(self, other: ScalarLike) -> "SymScalar":
        return _as_scalar(other).__add__(self)

    def __sub__(self, other: ScalarLike) -> "SymScalar":
        o = _as_scalar(other)
        return SymScalar(f"({self.expr} - {o.expr})")

    def __rsub__(self, other: ScalarLike) -> "SymScalar":
        return _as_scalar(other).__sub__(self)

    def __mul__(self, other: ScalarLike) -> "SymScalar":
        o = _as_scalar(other)
        return SymScalar(f"({self.expr} * {o.expr})")

    def __rmul__(self, other: ScalarLike) -> "SymScalar":
        return _as_scalar(other).__mul__(self)

    def __truediv__(self, other: ScalarLike) -> "SymScalar":
        o = _as_scalar(other)
        return SymScalar(f"({self.expr} / {o.expr})")

    def __rtruediv__(self, other: ScalarLike) -> "SymScalar":
        return _as_scalar(other).__truediv__(self)

    def __pow__(self, other: Union[int, float, Fraction]) -> "SymScalar":
        return SymScalar(f"(({self.expr}) ** ({_const_str(other)}))")

    def exp(self) -> "SymScalar":
        return SymScalar(f"exp({self.expr})")

    def log(self) -> "SymScalar":
        return SymScalar(f"log({self.expr})")

    def sin(self) -> "SymScalar":
        return SymScalar(f"sin({self.expr})")

    def cos(self) -> "SymScalar":
        return SymScalar(f"cos({self.expr})")

    def tan(self) -> "SymScalar":
        return SymScalar(f"tan({self.expr})")

    def sinh(self) -> "SymScalar":
        return SymScalar(f"sinh({self.expr})")

    def cosh(self) -> "SymScalar":
        return SymScalar(f"cosh({self.expr})")

    def tanh(self) -> "SymScalar":
        return SymScalar(f"tanh({self.expr})")

    def sigmoid(self) -> "SymScalar":
        return SymScalar(f"sigmoid({self.expr})")

    def silu(self) -> "SymScalar":
        return SymScalar(f"silu({self.expr})")

    def softplus(self) -> "SymScalar":
        return SymScalar(f"softplus({self.expr})")

    def sqrt(self) -> "SymScalar":
        return SymScalar(f"sqrt({self.expr})")

    def rsqrt(self) -> "SymScalar":
        return SymScalar(f"rsqrt({self.expr})")


class SymTensor:
    """1D or 2D symbolic tensor proxy for tracing vector/matrix ML ops."""

    def __init__(self, data: Sequence[Any], shape: Optional[Tuple[int, ...]] = None) -> None:
        if shape is not None:
            self.shape = shape
            self.data = list(data)
        elif data and isinstance(data[0], (list, tuple)):
            rows = len(data)
            cols = len(data[0])
            self.shape = (rows, cols)
            self.data = [_as_scalar(v) for row in data for v in row]
        else:
            self.shape = (len(data),)
            self.data = [_as_scalar(v) for v in data]

    @classmethod
    def symbolic(cls, name: str, shape: Tuple[int, ...]) -> "SymTensor":
        if len(shape) == 0:
            return cls([SymScalar(name)], shape=(1,))
        if len(shape) == 1:
            return cls([SymScalar(f"{name}_{i}") for i in range(shape[0])], shape=shape)
        if len(shape) == 2:
            r, c = shape
            return cls(
                [SymScalar(f"{name}_{i}_{j}") for i in range(r) for j in range(c)],
                shape=shape,
            )
        raise ValueError(f"SymTensor supports 1D/2D shapes, got {shape}")

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, idx: Union[int, Tuple[int, int]]) -> Union[SymScalar, "SymTensor"]:
        if len(self.shape) == 1:
            assert isinstance(idx, int)
            return self.data[idx]
        r, c = self.shape
        if isinstance(idx, tuple):
            i, j = idx
            return self.data[i * c + j]
        return SymTensor(self.data[idx * c : (idx + 1) * c], shape=(c,))

    def _map(self, fn: Callable[[SymScalar], SymScalar]) -> "SymTensor":
        return SymTensor([fn(x) for x in self.data], shape=self.shape)

    def _binop(self, other: Union["SymTensor", ScalarLike], op: Callable[[SymScalar, SymScalar], SymScalar]) -> "SymTensor":
        if isinstance(other, SymTensor):
            if self.shape == other.shape:
                return SymTensor([op(a, b) for a, b in zip(self.data, other.data)], shape=self.shape)
            if len(self.shape) == 2 and len(other.shape) == 1 and self.shape[1] == other.shape[0]:
                r, c = self.shape
                return SymTensor([op(self.data[i * c + j], other.data[j]) for i in range(r) for j in range(c)], shape=self.shape)
            if len(self.shape) == 1 and len(other.shape) == 2 and self.shape[0] == other.shape[1]:
                r, c = other.shape
                return SymTensor([op(self.data[j], other.data[i * c + j]) for i in range(r) for j in range(c)], shape=other.shape)
            raise ValueError(f"Incompatible shapes: {self.shape} vs {other.shape}")
        s = _as_scalar(other)
        return SymTensor([op(a, s) for a in self.data], shape=self.shape)

    def __neg__(self) -> "SymTensor":
        return self._map(lambda x: -x)

    def __add__(self, other: Union["SymTensor", ScalarLike]) -> "SymTensor":
        return self._binop(other, operator.add)

    def __radd__(self, other: ScalarLike) -> "SymTensor":
        s = _as_scalar(other)
        return self._map(lambda x: s + x)

    def __sub__(self, other: Union["SymTensor", ScalarLike]) -> "SymTensor":
        return self._binop(other, operator.sub)

    def __rsub__(self, other: ScalarLike) -> "SymTensor":
        s = _as_scalar(other)
        return self._map(lambda x: s - x)

    def __mul__(self, other: Union["SymTensor", ScalarLike]) -> "SymTensor":
        return self._binop(other, operator.mul)

    def __rmul__(self, other: ScalarLike) -> "SymTensor":
        s = _as_scalar(other)
        return self._map(lambda x: s * x)

    def __truediv__(self, other: Union["SymTensor", ScalarLike]) -> "SymTensor":
        return self._binop(other, operator.truediv)

    def __rtruediv__(self, other: ScalarLike) -> "SymTensor":
        s = _as_scalar(other)
        return self._map(lambda x: s / x)

    def __pow__(self, power: Union[int, float, Fraction]) -> "SymTensor":
        return self._map(lambda x: x ** power)

    def __matmul__(self, other: "SymTensor") -> Union[SymScalar, "SymTensor"]:
        if len(self.shape) == 1 and len(other.shape) == 1:
            if self.shape[0] != other.shape[0]:
                raise ValueError(f"Dot shape mismatch: {self.shape} @ {other.shape}")
            acc = self.data[0] * other.data[0]
            for a, b in zip(self.data[1:], other.data[1:]):
                acc = acc + a * b
            return acc
        if len(self.shape) == 2 and len(other.shape) == 2:
            m, k = self.shape
            k2, n = other.shape
            if k != k2:
                raise ValueError(f"Matmul shape mismatch: {self.shape} @ {other.shape}")
            out: List[SymScalar] = []
            for i in range(m):
                for j in range(n):
                    acc = self.data[i * k] * other.data[j]
                    for t in range(1, k):
                        acc = acc + self.data[i * k + t] * other.data[t * n + j]
                    out.append(acc)
            return SymTensor(out, shape=(m, n))
        raise ValueError(f"Unsupported matmul shapes: {self.shape} @ {other.shape}")

    def sum(self) -> SymScalar:
        acc = self.data[0]
        for x in self.data[1:]:
            acc = acc + x
        return acc

    def mean(self) -> SymScalar:
        return self.sum() / len(self.data)

    def exp(self) -> "SymTensor":
        return self._map(lambda x: x.exp())

    def log(self) -> "SymTensor":
        return self._map(lambda x: x.log())

    def sin(self) -> "SymTensor":
        return self._map(lambda x: x.sin())

    def cos(self) -> "SymTensor":
        return self._map(lambda x: x.cos())

    def tan(self) -> "SymTensor":
        return self._map(lambda x: x.tan())

    def sinh(self) -> "SymTensor":
        return self._map(lambda x: x.sinh())

    def cosh(self) -> "SymTensor":
        return self._map(lambda x: x.cosh())

    def tanh(self) -> "SymTensor":
        return self._map(lambda x: x.tanh())

    def sigmoid(self) -> "SymTensor":
        return self._map(lambda x: x.sigmoid())

    def silu(self) -> "SymTensor":
        return self._map(lambda x: x.silu())

    def softplus(self) -> "SymTensor":
        return self._map(lambda x: x.softplus())

    def sqrt(self) -> "SymTensor":
        return self._map(lambda x: x.sqrt())

    def rsqrt(self) -> "SymTensor":
        return self._map(lambda x: x.rsqrt())

    def softmax(self) -> "SymTensor":
        if len(self.shape) == 1:
            exps = self.exp()
            denom = exps.sum()
            return exps / denom
        r, c = self.shape
        out: List[SymScalar] = []
        for i in range(r):
            row = SymTensor(self.data[i * c : (i + 1) * c], shape=(c,)).softmax()
            out.extend(row.data)
        return SymTensor(out, shape=(r, c))

    def log_softmax(self) -> "SymTensor":
        if len(self.shape) == 1:
            lse = self.exp().sum().log()
            return self - lse
        r, c = self.shape
        out: List[SymScalar] = []
        for i in range(r):
            row = SymTensor(self.data[i * c : (i + 1) * c], shape=(c,)).log_softmax()
            out.extend(row.data)
        return SymTensor(out, shape=(r, c))


def _flatten_outputs(out: Any) -> List[SymScalar]:
    if isinstance(out, SymScalar):
        return [out]
    if isinstance(out, SymTensor):
        return list(out.data)
    if isinstance(out, (list, tuple)):
        res: List[SymScalar] = []
        for item in out:
            res.extend(_flatten_outputs(item))
        return res
    return [_as_scalar(out)]


@dataclass(frozen=True)
class VerificationReport:
    equivalent: bool
    num_outputs: int
    mismatches: Tuple[Tuple[int, str, str], ...]
    elapsed_ms: float


def verify_callable(
    fn_a: Callable[..., Any],
    fn_b: Callable[..., Any],
    shapes: Mapping[str, Tuple[int, ...]],
) -> VerificationReport:
    """Trace two Python callables on symbolic tensors and verify every output mod p."""
    t0 = time.perf_counter()
    inputs = {
        name: SymScalar(name) if len(shape) == 0 else SymTensor.symbolic(name, shape)
        for name, shape in shapes.items()
    }
    outs_a = _flatten_outputs(fn_a(**inputs))
    outs_b = _flatten_outputs(fn_b(**inputs))
    if len(outs_a) != len(outs_b):
        raise ValueError(f"Output arity mismatch: {len(outs_a)} vs {len(outs_b)}")
    mismatches: List[Tuple[int, str, str]] = []
    for idx, (a, b) in enumerate(zip(outs_a, outs_b)):
        if not equivalent(a.expr, b.expr):
            mismatches.append((idx, a.expr, b.expr))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return VerificationReport(
        equivalent=not mismatches,
        num_outputs=len(outs_a),
        mismatches=tuple(mismatches),
        elapsed_ms=elapsed_ms,
    )


def _trace_fx_graph(module: Any, inputs: Mapping[str, Union[SymScalar, SymTensor]]) -> Any:
    """Interpret a `torch.fx.GraphModule` over `SymTensor` / `SymScalar`."""
    import torch
    import torch.fx as fx
    import torch.nn.functional as F

    gm = module if isinstance(module, fx.GraphModule) else fx.symbolic_trace(module)
    env: Dict[str, Any] = {}

    def _lift_tensor(t: Any) -> Union[SymScalar, SymTensor]:
        arr = t.detach().cpu().tolist()
        if not isinstance(arr, list):
            return _as_scalar(float(arr))
        return SymTensor(arr)

    def _resolve(arg: Any) -> Any:
        if isinstance(arg, fx.Node):
            return env[arg.name]
        if isinstance(arg, (list, tuple)):
            return type(arg)(_resolve(a) for a in arg)
        if isinstance(arg, dict):
            return {k: _resolve(v) for k, v in arg.items()}
        return arg

    fn_map: Dict[Any, Callable[..., Any]] = {
        operator.add: operator.add,
        operator.sub: operator.sub,
        operator.mul: operator.mul,
        operator.truediv: operator.truediv,
        operator.neg: operator.neg,
        operator.pow: operator.pow,
        operator.matmul: operator.matmul,
        torch.add: operator.add,
        torch.sub: operator.sub,
        torch.mul: operator.mul,
        torch.div: operator.truediv,
        torch.pow: operator.pow,
        torch.matmul: operator.matmul,
        torch.exp: lambda x: x.exp(),
        torch.log: lambda x: x.log(),
        torch.sin: lambda x: x.sin(),
        torch.cos: lambda x: x.cos(),
        torch.tan: lambda x: x.tan(),
        torch.sinh: lambda x: x.sinh(),
        torch.cosh: lambda x: x.cosh(),
        torch.tanh: lambda x: x.tanh(),
        torch.sigmoid: lambda x: x.sigmoid(),
        torch.sqrt: lambda x: x.sqrt(),
        torch.rsqrt: lambda x: x.rsqrt(),
        torch.sum: lambda x, *_, **__: x.sum(),
        torch.mean: lambda x, *_, **__: x.mean(),
        F.silu: lambda x, *_, **__: x.silu(),
        F.softplus: lambda x, *_, **__: x.softplus(),
        F.sigmoid: lambda x: x.sigmoid(),
        F.tanh: lambda x: x.tanh(),
        F.softmax: lambda x, *_, **__: x.softmax(),
        F.log_softmax: lambda x, *_, **__: x.log_softmax(),
    }

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if node.target not in inputs:
                raise KeyError(f"Missing shape for FX placeholder {node.target!r}")
            env[node.name] = inputs[node.target]
        elif node.op == "get_attr":
            attr = gm
            for part in node.target.split("."):
                attr = getattr(attr, part)
            env[node.name] = _lift_tensor(attr)
        elif node.op == "call_function":
            args = _resolve(node.args)
            kwargs = _resolve(node.kwargs)
            if node.target not in fn_map:
                raise NotImplementedError(f"Unsupported FX call_function: {node.target}")
            env[node.name] = fn_map[node.target](*args, **kwargs)
        elif node.op == "call_method":
            args = _resolve(node.args)
            kwargs = _resolve(node.kwargs)
            recv, rest = args[0], args[1:]
            meth = getattr(recv, node.target)
            env[node.name] = meth(*rest, **kwargs) if not kwargs else meth(*rest)
        elif node.op == "output":
            return _resolve(node.args[0])
        else:
            raise NotImplementedError(f"Unsupported FX node op: {node.op}")
    raise RuntimeError("FX graph terminated without an output node")


def verify_fx(
    mod_a: Any,
    mod_b: Any,
    shapes: Mapping[str, Tuple[int, ...]],
) -> VerificationReport:
    """Symbolically trace two `torch.nn.Module` / `torch.fx.GraphModule` objects and verify mod p."""
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "verify_fx requires PyTorch (`pip install torch`). "
            "Use `verify_callable` for zero-dependency Python tracing."
        ) from exc

    t0 = time.perf_counter()
    inputs = {
        name: SymScalar(name) if len(shape) == 0 else SymTensor.symbolic(name, shape)
        for name, shape in shapes.items()
    }
    outs_a = _flatten_outputs(_trace_fx_graph(mod_a, inputs))
    outs_b = _flatten_outputs(_trace_fx_graph(mod_b, inputs))
    if len(outs_a) != len(outs_b):
        raise ValueError(f"Output arity mismatch: {len(outs_a)} vs {len(outs_b)}")
    mismatches: List[Tuple[int, str, str]] = []
    for idx, (a, b) in enumerate(zip(outs_a, outs_b)):
        if not equivalent(a.expr, b.expr):
            mismatches.append((idx, a.expr, b.expr))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return VerificationReport(
        equivalent=not mismatches,
        num_outputs=len(outs_a),
        mismatches=tuple(mismatches),
        elapsed_ms=elapsed_ms,
    )


if __name__ == "__main__":
    # 1. RMSNorm: reference x / sqrt(mean(x^2) + eps) * w vs fused rsqrt kernel
    def ref_rmsnorm(x: SymTensor, w: SymTensor) -> SymTensor:
        return (x / ((x ** 2).mean() + 1e-5).sqrt()) * w

    def fused_rmsnorm(x: SymTensor, w: SymTensor) -> SymTensor:
        return x * ((x ** 2).mean() + 0.00001).rsqrt() * w

    def buggy_rmsnorm(x: SymTensor, w: SymTensor) -> SymTensor:
        return x * ((x ** 2).mean() + 1e-5 + 1e-18).rsqrt() * w

    r1 = verify_callable(ref_rmsnorm, fused_rmsnorm, {"x": (4,), "w": (4,)})
    r1_bug = verify_callable(ref_rmsnorm, buggy_rmsnorm, {"x": (4,), "w": (4,)})
    assert r1.equivalent and not r1_bug.equivalent
    print(f"RMSNorm (4-d):       equiv={r1.equivalent} ({r1.elapsed_ms:.1f} ms) | 1e-18 eps bug caught={not r1_bug.equivalent}")

    # 2. LayerNorm: two-pass variance E[(x - mu)^2] vs single-pass E[x^2] - E[x]^2
    def ref_layernorm(x: SymTensor, w: SymTensor, b: SymTensor) -> SymTensor:
        mu = x.mean()
        var = ((x - mu) ** 2).mean()
        return ((x - mu) / (var + 1e-5).sqrt()) * w + b

    def singlepass_layernorm(x: SymTensor, w: SymTensor, b: SymTensor) -> SymTensor:
        mu = x.mean()
        var = (x ** 2).mean() - mu ** 2
        return (x - mu) * (var + 1e-5).rsqrt() * w + b

    r2 = verify_callable(ref_layernorm, singlepass_layernorm, {"x": (4,), "w": (4,), "b": (4,)})
    assert r2.equivalent
    print(f"LayerNorm 1-pass:    equiv={r2.equivalent} ({r2.elapsed_ms:.1f} ms)")

    # 3. RoPE relative-position inner product theorem: <RoPE(q, m), RoPE(k, n)> == <RoPE(q, m - n), k>
    def rope_2d(v: SymTensor, theta: SymScalar) -> SymTensor:
        c, s = theta.cos(), theta.sin()
        return SymTensor([v[0] * c - v[1] * s, v[0] * s + v[1] * c])

    def rope_dot_abs(q: SymTensor, k: SymTensor, m: SymScalar, n: SymScalar) -> SymScalar:
        return rope_2d(q, m) @ rope_2d(k, n)

    def rope_dot_rel(q: SymTensor, k: SymTensor, m: SymScalar, n: SymScalar) -> SymScalar:
        return rope_2d(q, m - n) @ k

    r3 = verify_callable(rope_dot_abs, rope_dot_rel, {"q": (2,), "k": (2,), "m": (), "n": ()})
    assert r3.equivalent
    print(f"RoPE relative dot:   equiv={r3.equivalent} ({r3.elapsed_ms:.1f} ms)")

    # 4. SwiGLU fused gate vs explicit exp
    r4 = verify_callable(
        lambda x, y: x.silu() * y,
        lambda x, y: (x * x.exp() / (x.exp() + 1)) * y,
        {"x": (4,), "y": (4,)},
    )
    assert r4.equivalent
    print(f"SwiGLU fused (4-d):  equiv={r4.equivalent} ({r4.elapsed_ms:.1f} ms)")

    # 5. Online Softmax (1000x scale, running-max tiled shift) vs Global Softmax
    def global_softmax_1000(z: SymTensor) -> SymTensor:
        return (z * 1000).softmax()

    def online_softmax_1000(z: SymTensor) -> SymTensor:
        zs = z * 1000
        # Shift by z_0 in tile 1, then rescale by exp(z_0 - z_2) in tile 2
        m1, m2 = zs[0], zs[2]
        l1 = (zs[0] - m1).exp() + (zs[1] - m1).exp()
        l2 = l1 * (m1 - m2).exp() + (zs[2] - m2).exp() + (zs[3] - m2).exp()
        return SymTensor([
            (zs[0] - m1).exp() * (m1 - m2).exp() / l2,
            (zs[1] - m1).exp() * (m1 - m2).exp() / l2,
            (zs[2] - m2).exp() / l2,
            (zs[3] - m2).exp() / l2,
        ])

    r5 = verify_callable(global_softmax_1000, online_softmax_1000, {"z": (4,)})
    assert r5.equivalent
    print(f"Online Softmax 1000x: equiv={r5.equivalent} ({r5.elapsed_ms:.1f} ms)")

    # 6. DPO Loss (-log sigmoid vs softplus) + 1e-18 bias bug
    r6 = verify_callable(
        lambda w, l: -(0.1 * (w - l)).sigmoid().log(),
        lambda w, l: (-0.1 * (w - l)).softplus(),
        {"w": (), "l": ()},
    )
    r6_bug = verify_callable(
        lambda w, l: -(0.1 * (w - l)).sigmoid().log(),
        lambda w, l: (-0.1 * (w - l)).softplus() + 1e-18,
        {"w": (), "l": ()},
    )
    assert r6.equivalent and not r6_bug.equivalent
    print(f"DPO loss (beta=0.1): equiv={r6.equivalent} ({r6.elapsed_ms:.1f} ms) | 1e-18 bias caught={not r6_bug.equivalent}")
    print("fx_verifier.py: ok")
