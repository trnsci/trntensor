"""
Dispatch-path selection (native TorchNeuron vs XLA vs CPU), lazy
registration of the ``trntensor::`` custom ops, launch routing, path-aware
FLOP thresholds, residency helpers, and the dormant XLA deprecation hook.

CPU-only: ``torch_neuronx`` and ``torch_xla`` are replaced with stand-ins via
``sys.modules`` / ``find_spec`` monkeypatching, so these run in the default
``pytest -m "not neuron"`` job on any host.
"""

import importlib.util
import math
import os
import re
import subprocess
import sys
import types
import warnings

import pytest
import torch

import trntensor
import trntensor.nki
from trntensor.nki import _kernels, dispatch

_REAL_FIND_SPEC = importlib.util.find_spec

EXPECTED_OPS = {
    "matmul",
    "batched_matmul",
    "mp2_energy",
    "ao_to_mo_transform",
    "mp2_energy_row",
    "ao_to_mo_trn2",
    "ao_to_mo_trn2_packed",
    "ao_to_mo_trn2_packed_blocked",
    "df_half_packed",
    "df_exchange_syrk",
    "df_coulomb_d",
    "df_coulomb_j",
}


@pytest.fixture(autouse=True)
def reset_dispatch_state(monkeypatch):
    """Each test sees an undetected path and an unregistered op table."""
    monkeypatch.setattr(dispatch, "_dispatch_path", None)
    monkeypatch.setattr(dispatch, "_native_ops", None)
    monkeypatch.setattr(dispatch, "_xla_deprecation_emitted", False)
    monkeypatch.setattr(dispatch, "_api_deprecations_emitted", set())
    monkeypatch.delenv("TRNSCI_NKI_DISPATCH", raising=False)
    monkeypatch.delenv("TRNSCI_XLA_DEPRECATION", raising=False)
    # Drop any `_native` left by an earlier test so registration re-runs.
    monkeypatch.delitem(sys.modules, "trntensor.nki._native", raising=False)
    monkeypatch.delattr(trntensor.nki, "_native", raising=False)
    trntensor.clear_plan_cache()
    yield
    trntensor.clear_plan_cache()


def _fake_native_torch_neuronx(device_count=1, recorded=None):
    """Stand-in for the TorchNeuron `torch_neuronx` (exports `nki_op`)."""
    mod = types.ModuleType("torch_neuronx")

    def nki_op(name, fn=None, mutates_args={}, fake_fn=None):  # noqa: B006
        def dec(f):
            if recorded is not None:
                recorded[name] = (f, mutates_args, fake_fn)
            return f

        return dec if fn is None else dec(fn)

    mod.nki_op = nki_op
    mod.device_count = lambda: device_count
    return mod


def _fake_xla_torch_neuronx():
    """Stand-in for the XLA-lineage `torch_neuronx` (no `nki_op`)."""
    mod = types.ModuleType("torch_neuronx")
    mod.trace = lambda *a, **k: None
    return mod


def _set_torch_xla_present(monkeypatch, present: bool):
    def find_spec(name, *args, **kwargs):
        if name == "torch_xla":
            return object() if present else None
        return _REAL_FIND_SPEC(name, *args, **kwargs)

    monkeypatch.setattr(dispatch.importlib.util, "find_spec", find_spec)


def _accept_neuron_device(monkeypatch):
    # Off-hardware, "neuron" is not a registered torch device type.
    real_device = torch.device

    def device(spec, *args, **kwargs):
        if spec == dispatch._NEURON_DEVICE:
            return real_device("cpu")
        return real_device(spec, *args, **kwargs)

    monkeypatch.setattr(dispatch.torch, "device", device)


def _no_xla(*_):
    raise AssertionError("_to_xla must not run on the native path")


@pytest.fixture
def native_host(monkeypatch):
    """The native path with CPU standing in for the `neuron` device.

    Kernels resolve to `_native_ops`, which each test fills with torch
    stand-ins; `_to_xla` raises so any XLA leak fails the test.
    """
    monkeypatch.setattr(dispatch, "HAS_NKI", True)
    monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
    monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
    monkeypatch.setattr(dispatch, "_dispatch_path", "native")
    monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
    monkeypatch.setattr(dispatch, "_DEVICE_TYPES", ("xla", "cpu"))
    for name in (
        "_MIN_NKI_FLOPS",
        "_MIN_NKI_FLOPS_PINNED",
        "_MIN_NKI_FLOPS_NATIVE",
        "_MIN_NKI_FLOPS_NATIVE_PINNED",
    ):
        monkeypatch.setattr(dispatch, name, 0)
    monkeypatch.setattr(dispatch, "_to_xla", _no_xla)

    def no_raw_kernel(*a, **k):
        raise AssertionError("raw kernel must not be called on the native path")

    for kname in (
        "matmul_kernel",
        "batched_matmul_kernel",
        "mp2_energy_kernel",
        "ao_to_mo_transform_kernel",
        "mp2_energy_row_kernel",
        "ao_to_mo_trn2_kernel",
        "ao_to_mo_trn2_packed_kernel",
        "ao_to_mo_trn2_packed_blocked_kernel",
        "df_half_packed_kernel",
        "df_exchange_syrk_kernel",
        "df_coulomb_d_kernel",
        "df_coulomb_j_kernel",
    ):
        monkeypatch.setattr(_kernels, kname, no_raw_kernel, raising=False)
    # Force NKI: under "auto" the native path runs the fused quantum
    # kernels as aten (measured faster on Trn2), and these tests check the
    # kernel launch itself.
    monkeypatch.setattr(dispatch, "_backend", "nki")
    monkeypatch.setenv("TRNTENSOR_REQUIRE_NKI", "1")
    monkeypatch.setattr(dispatch, "_REQUIRE_NKI", True)
    calls: list[tuple[str, dict]] = []
    yield calls


def _explicit_nki_no_require(monkeypatch):
    """``native_host`` without TRNTENSOR_REQUIRE_NKI: float64 under explicit
    NKI runs the fp32 kernel (with a one-time warning) instead of raising."""
    monkeypatch.delenv("TRNTENSOR_REQUIRE_NKI", raising=False)
    monkeypatch.setattr(dispatch, "_REQUIRE_NKI", False)
    monkeypatch.setattr(dispatch, "_fp64_warned", set())


def _install_ops(monkeypatch, calls, **impls):
    def wrap(name, fn):
        def op(*args, **kwargs):
            calls.append((name, kwargs))
            return fn(*args, **kwargs)

        return op

    monkeypatch.setattr(dispatch, "_native_ops", {n: wrap(n, f) for n, f in impls.items()})


def _df_half_stand_in(eri_v, img, C_occ, nub=8, tp=0, tail=0):
    """CPU stand-in for ``df_half_packed``: replays the batched gather from the
    index images and half-transforms into ``Xt[P, g, i, v]``."""
    npc, nvg = img.shape[0], img.shape[1]
    w0, nbp = eri_v.shape[1], C_occ.shape[0]
    tp = tp or w0
    widths = [tp] * (npc - 1) + [tail or tp]
    nvc, nkb = nbp // nvg, nbp // 128
    assert img.dtype == torch.uint32 and img.shape == (npc, nvg, 128, nkb * nvc)
    idx = img.view(torch.int32).long()
    flat = eri_v.reshape(-1)
    full = torch.empty(nbp, nbp, sum(widths))
    for c, w in enumerate(widths):
        for g in range(nvg):
            for k in range(nkb):
                for b in range(nvc // nub):
                    blk = idx[c, g, :, k * nvc + b * nub : k * nvc + (b + 1) * nub]
                    starts = blk.T.flatten() * w0
                    rows = flat[starts[:, None] + torch.arange(w)].reshape(128, nub, w)
                    v0 = g * nvc + b * nub
                    full[k * 128 : (k + 1) * 128, v0 : v0 + nub, c * tp : c * tp + w] = rows
    x = torch.einsum("li,lnP->Pin", C_occ, full)  # (P, i, ν)
    return x.reshape(sum(widths), -1, nvg, nvc).permute(0, 2, 1, 3).contiguous()


def _df_syrk_stand_in(xt, kin, banks=6):
    """CPU stand-in for ``df_exchange_syrk``: adds ``X Xᵀ`` to the two partials
    unevenly (their sum is what counts)."""
    nr, nvg, nop, nvc = xt.shape
    assert nop % 2 == 0  # nocc padded even for the program split
    xm = xt.permute(1, 3, 0, 2).reshape(nvg * nvc, -1)
    k = xm @ xm.T
    return kin + torch.stack([0.25 * k, 0.75 * k])


class TestDispatchPathSelection:
    def test_native_when_nki_op_and_device(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, True)
        assert dispatch._get_dispatch_path() == "native"

    def test_native_probe_does_not_touch_torch_xla(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        monkeypatch.setitem(sys.modules, "torch_xla", None)

        def find_spec(name, *args, **kwargs):
            assert name != "torch_xla", "native probe must not look up torch_xla"
            return _REAL_FIND_SPEC(name, *args, **kwargs)

        monkeypatch.setattr(dispatch.importlib.util, "find_spec", find_spec)
        assert dispatch._get_dispatch_path() == "native"

    def test_xla_when_torch_neuronx_has_no_nki_op(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_xla_torch_neuronx())
        _set_torch_xla_present(monkeypatch, True)
        assert dispatch._get_dispatch_path() == "xla"

    def test_xla_when_native_has_no_device(self, monkeypatch):
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(device_count=0)
        )
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, True)
        assert dispatch._get_dispatch_path() == "xla"

    def test_not_native_when_neuron_device_type_unregistered(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _set_torch_xla_present(monkeypatch, False)
        assert dispatch._get_dispatch_path() == "cpu"

    def test_not_native_when_device_count_raises(self, monkeypatch):
        mod = _fake_native_torch_neuronx()

        def boom():
            raise RuntimeError("no runtime")

        mod.device_count = boom
        monkeypatch.setitem(sys.modules, "torch_neuronx", mod)
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, False)
        assert dispatch._get_dispatch_path() == "cpu"

    def test_cpu_when_nothing_installed(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", None)  # import raises
        _set_torch_xla_present(monkeypatch, False)
        assert dispatch._get_dispatch_path() == "cpu"

    def test_detection_is_cached(self, monkeypatch):
        calls = []

        def detect():
            calls.append(1)
            return "xla"

        monkeypatch.setattr(dispatch, "_detect_dispatch_path", detect)
        assert dispatch._get_dispatch_path() == "xla"
        assert dispatch._get_dispatch_path() == "xla"
        assert len(calls) == 1


class TestDispatchOverride:
    """TRNSCI_NKI_DISPATCH=auto|native|xla (suite-wide) pins the path."""

    def _both_lineages(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, True)

    def test_auto_prefers_native(self, monkeypatch):
        self._both_lineages(monkeypatch)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "auto")
        assert dispatch._get_dispatch_path() == "native"

    def test_force_xla_when_both_available(self, monkeypatch):
        self._both_lineages(monkeypatch)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "XLA")
        assert dispatch._get_dispatch_path() == "xla"

    def test_force_native_without_backend_raises(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_xla_torch_neuronx())
        _set_torch_xla_present(monkeypatch, True)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "native")
        with pytest.raises(RuntimeError, match="TRNSCI_NKI_DISPATCH=native"):
            dispatch._get_dispatch_path()

    def test_force_xla_without_torch_xla_raises(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, False)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "xla")
        with pytest.raises(RuntimeError, match="TRNSCI_NKI_DISPATCH=xla"):
            dispatch._get_dispatch_path()

    def test_unknown_value_raises(self, monkeypatch):
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "cuda")
        with pytest.raises(ValueError, match="auto, native, or xla"):
            dispatch._get_dispatch_path()


class TestLaunchRouting:
    def test_native_launch_uses_custom_op_not_xla(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
        seen = {}

        def op(a, b, use_sr=False):
            seen["use_sr"] = use_sr
            return a + b

        monkeypatch.setattr(dispatch, "_native_ops", {"matmul": op})

        def no_kernel(*t, **k):
            raise AssertionError("raw kernel must not be called on the native path")

        monkeypatch.setattr(dispatch, "_to_xla", _no_xla)
        out = dispatch._launch(no_kernel, "matmul", torch.ones(2, 1), torch.ones(2, 1), use_sr=True)
        assert torch.equal(out, torch.full((2, 1), 2.0))
        assert out.device.type == "cpu"
        assert seen["use_sr"] is True

    def test_xla_launch_calls_kernel_via_to_xla(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        moved = []

        def fake_to_xla(*tensors):
            moved.append(len(tensors))
            return list(tensors), tensors[0].device

        monkeypatch.setattr(dispatch, "_to_xla", fake_to_xla)

        def no_ops():
            raise AssertionError("native ops must not load on the XLA path")

        monkeypatch.setattr(dispatch, "_get_native_ops", no_ops)
        out = dispatch._launch(
            lambda x, y, use_sr=False: x * 3, "matmul", torch.ones(4, 1), torch.ones(1, 1)
        )
        assert moved == [2]
        assert torch.equal(out, torch.full((4, 1), 3.0))

    def test_cpu_launch_keeps_pre_native_behaviour(self, monkeypatch):
        # No device path: the launch goes through `_to_xla`, which raises
        # when torch_xla is absent — the same failure as before.
        monkeypatch.setattr(dispatch, "_dispatch_path", "cpu")
        monkeypatch.setitem(sys.modules, "torch_xla", None)
        with pytest.raises(ImportError):
            dispatch._launch(lambda x, y: x, "matmul", torch.ones(1, 1), torch.ones(1, 1))


class _FakeKernel:
    """Stands in for an `@nki.jit` kernel (has `.func`)."""

    func = None


_REAL_CHECK = dispatch._check_kernel_operands


class TestEagerHandle:
    """Eager native calls go through a cached handle, not the custom op."""

    @pytest.fixture
    def eager(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
        monkeypatch.setattr(dispatch, "_eager_handles", {})
        monkeypatch.setattr(dispatch, "_eager_call_ok", lambda tensors: True)
        built = []

        def wrap(kernel):
            built.append(kernel)
            return lambda *t, **kw: ("handle", t, kw)

        monkeypatch.setattr(dispatch, "_wrap_nki", wrap)

        def op(*t, **kw):
            return ("op", t, kw)

        ops = {"k": op, "k2": op, "conv": op, "composite": op}
        monkeypatch.setattr(dispatch, "_native_ops", ops)
        kernels = {"k": _FakeKernel(), "k2": _FakeKernel(), "conv": _FakeKernel()}
        entries = {"k": (kernels["k"], ()), "k2": (kernels["k2"], ())}
        entries["conv"] = (kernels["conv"], (None, int, tuple))
        monkeypatch.setattr(dispatch, "_native_kernel", entries.get)
        # The fake ops are not in KERNEL_OPERAND_DTYPES; the dtype check on
        # this path has its own test below.
        monkeypatch.setattr(dispatch, "_check_kernel_operands", lambda name, tensors: None)
        return built, kernels

    def test_native_call_checks_operand_dtypes(self, eager, monkeypatch):
        """Every native launch, handle or op, checks the operand dtypes first
        (a direct `_native_call`, as the MP2 row driver makes, included)."""
        built, kernels = eager
        monkeypatch.setattr(dispatch, "_check_kernel_operands", _REAL_CHECK)
        monkeypatch.setattr(dispatch, "_native_kernel", lambda name: (kernels["k"], ()))
        a = torch.ones(2, 2, dtype=torch.float64)
        with pytest.raises(TypeError, match="matmul"):
            dispatch._native_call("matmul", [a, a])
        assert built == []
        assert dispatch._native_call("matmul", [a.float(), a.float()])[0] == "handle"

    def test_handle_built_once_and_skips_op(self, eager):
        built, kernels = eager
        x = torch.ones(1)
        for _ in range(3):
            assert dispatch._native_call("k", [x])[0] == "handle"
        assert built == [kernels["k"]]

    def test_one_handle_per_kernel(self, eager):
        built, kernels = eager
        for name in ("k", "k2", "k"):
            dispatch._native_call(name, [torch.ones(1)])
        assert built == [kernels["k"], kernels["k2"]]

    def test_static_args_pass_through_unchanged(self, eager):
        x = torch.ones(1)
        path, args, kw = dispatch._native_call("k", [x, 16, 3], {"flag": True})
        assert path == "handle"
        assert args[0] is x and args[1:] == (16, 3) and kw == {"flag": True}

    def test_body_conversions_applied(self, eager):
        x = torch.ones(1)
        path, args, _ = dispatch._native_call("conv", [x, True, [0, 1], 2.5])
        assert path == "handle"
        assert args[0] is x and args[1:] == (1, (0, 1), 2.5)
        assert type(args[1]) is int

    def test_composite_op_uses_op(self, eager):
        built, _ = eager
        assert dispatch._native_call("composite", [torch.ones(1)])[0] == "op"
        assert built == []

    def test_non_jit_callable_uses_op(self, eager, monkeypatch):
        built, _ = eager
        monkeypatch.setattr(dispatch, "_native_kernel", lambda name: ((lambda x: x), ()))
        assert dispatch._native_call("k", [torch.ones(1)])[0] == "op"
        assert built == []

    def test_no_handle_api_uses_op(self, eager, monkeypatch):
        monkeypatch.setattr(dispatch, "_wrap_nki", False)
        assert dispatch._native_call("k", [torch.ones(1)])[0] == "op"

    def test_launch_passes_consts_through_handle(self, eager, monkeypatch):
        seen = []

        def handle(*args, **kw):
            seen.append((args, kw))
            return args[0] + args[1]

        monkeypatch.setattr(dispatch, "_wrap_nki", lambda kernel: handle)
        a, b = torch.ones(2, 2), torch.ones(2, 2)
        out = dispatch._launch(None, "k", a, b, use_sr=True)
        assert seen[0][1] == {"use_sr": True}
        assert torch.equal(out, a + b)

    def test_missing_nki_api_resolves_to_unavailable(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_eager_handles", {})
        monkeypatch.setattr(dispatch, "_wrap_nki", None)
        monkeypatch.setitem(sys.modules, "torch_neuronx", types.ModuleType("torch_neuronx"))
        assert dispatch._eager_handle(_FakeKernel()) is None
        assert dispatch._wrap_nki is False

    def test_torch_neuronx_missing_resolves_to_unavailable(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_eager_handles", {})
        monkeypatch.setattr(dispatch, "_wrap_nki", None)
        monkeypatch.setitem(sys.modules, "torch_neuronx", None)
        assert dispatch._eager_handle(_FakeKernel()) is None
        assert dispatch._wrap_nki is False

    def test_native_kernel_unloaded_is_none(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "trntensor.nki._native", raising=False)
        assert dispatch._native_kernel("anything") is None

    def test_native_kernel_follows_the_module_attribute(self, monkeypatch):
        mod = types.ModuleType("m")
        native = types.ModuleType("trntensor.nki._native")
        native.KERNELS = {"k": (mod, "kern"), "c": (mod, "kern", (None, int))}
        monkeypatch.setitem(sys.modules, "trntensor.nki._native", native)
        assert dispatch._native_kernel("k") is None  # attribute absent (no nki)
        mod.kern = k = _FakeKernel()
        assert dispatch._native_kernel("k") == (k, ())
        assert dispatch._native_kernel("c") == (k, (None, int))
        assert dispatch._native_kernel("other") is None


class TestEagerKernelTable:
    """`_native.KERNELS` lists each op whose body is one kernel call, with that
    kernel and the conversions the body applies to its arguments.

    Checked on the source (AST): importing `_native` needs `torch_neuronx`."""

    @pytest.fixture
    def tree(self):
        import ast
        import pathlib

        return ast.parse((pathlib.Path(dispatch.__file__).parent / "_native.py").read_text())

    @staticmethod
    def _dict(tree, name):
        import ast

        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets
            ):
                return node.value
        raise AssertionError(f"no {name} in _native.py")

    def _table(self, tree):
        import ast

        out = {}
        d = self._dict(tree, "KERNELS")
        for k, v in zip(d.keys, d.values, strict=True):
            conv = ()
            if len(v.elts) > 2:
                conv = tuple(
                    None if isinstance(e, ast.Constant) and e.value is None else e.id
                    for e in v.elts[2].elts
                )
            out[k.value] = (v.elts[0].id, v.elts[1].value, conv)
        return out

    @staticmethod
    def _single_kernel_bodies(tree):
        """op function -> (module alias, kernel, conversions) when its body is
        imports plus `return <alias>.<kernel>(<its params, maybe converted>)`."""
        import ast

        out = {}
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            *pre, last = node.body
            if not all(isinstance(n, ast.Import | ast.ImportFrom) for n in pre):
                continue
            call = getattr(last, "value", None)
            if not (
                isinstance(last, ast.Return)
                and isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
            ):
                continue
            params = [a.arg for a in node.args.args]
            names, conv = [], []
            for a in call.args:
                if (
                    isinstance(a, ast.Call)
                    and isinstance(a.func, ast.Name)
                    and a.func.id in ("int", "tuple", "float")
                    and len(a.args) == 1
                    and isinstance(a.args[0], ast.Name)
                ):
                    names.append(a.args[0].id)
                    conv.append(a.func.id)
                elif isinstance(a, ast.Name):
                    names.append(a.id)
                    conv.append(None)
                else:
                    names.append(None)
                    conv.append(None)
            kws = [(k.arg, getattr(k.value, "id", None)) for k in call.keywords]
            if names + [v for _, v in kws] != params or any(k != v for k, v in kws):
                continue  # not a plain passthrough of the op's own arguments
            while conv and conv[-1] is None:
                conv.pop()
            out[node.name] = (call.func.value.id, call.func.attr, tuple(conv))
        return out

    def test_table_matches_op_bodies(self, tree):
        table = self._table(tree)
        bodies = self._single_kernel_bodies(tree)
        assert table
        for name, entry in table.items():
            assert bodies.get(name) == entry, name

    def test_every_single_kernel_op_is_listed(self, tree):
        import ast

        ops = self._dict(tree, "OPS")
        names = {k.value: v for k, v in zip(ops.keys, ops.values, strict=True)}
        bodies = self._single_kernel_bodies(tree)
        single = {k for k, v in names.items() if isinstance(v, ast.Name) and v.id in bodies}
        assert set(self._table(tree)) == single
        assert set(names) - single == set()


class TestEagerCallOk:
    """Only plain, grad-free, non-int64 neuron tensors outside compile qualify."""

    @pytest.fixture
    def cpu_is_kernel_device(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")

    def test_plain_tensors_accepted(self, cpu_is_kernel_device):
        assert dispatch._eager_call_ok([torch.ones(2), torch.ones(3, dtype=torch.bfloat16)])

    def test_int32_accepted(self, cpu_is_kernel_device):
        assert dispatch._eager_call_ok([torch.ones(2, dtype=torch.int32)])

    def test_requires_grad_rejected(self, cpu_is_kernel_device):
        assert not dispatch._eager_call_ok([torch.ones(2), torch.ones(2, requires_grad=True)])

    def test_int64_rejected(self, cpu_is_kernel_device):
        assert not dispatch._eager_call_ok([torch.ones(2, dtype=torch.int64)])

    def test_subclass_rejected(self, cpu_is_kernel_device):
        assert not dispatch._eager_call_ok([torch.nn.Parameter(torch.ones(2), False)])

    def test_cpu_tensors_rejected(self):
        assert not dispatch._eager_call_ok([torch.ones(1)])

    def test_flag_off(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_EAGER_HANDLE_ENABLED", False)
        assert not dispatch._eager_call_ok([])

    def test_compiling(self, monkeypatch):
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert not dispatch._eager_call_ok([])

    def test_no_tensors_outside_compile(self):
        assert dispatch._eager_call_ok([])

    def test_flag_parsed_from_env(self):
        code = "import trntensor.nki.dispatch as d; print(d._EAGER_HANDLE_ENABLED)"
        for value, expect in (("0", "False"), ("off", "False"), ("1", "True"), ("", "True")):
            out = subprocess.run(
                [sys.executable, "-c", code],
                env={**os.environ, "TRNTENSOR_NKI_EAGER_HANDLE": value},
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            assert out.splitlines()[-1] == expect, value


class TestPublicApiOnNativePath:
    """Every NKI entry point reaches its trntensor:: op through `_launch`."""

    def test_einsum_matmul_routes_to_matmul_op(self, native_host, monkeypatch):
        _install_ops(monkeypatch, native_host, matmul=lambda a, b, use_sr=False: a @ b)
        A, B = torch.randn(100, 70), torch.randn(70, 30)
        out = trntensor.einsum("ij,jk->ik", A, B)
        torch.testing.assert_close(out, A @ B)
        assert native_host == [("matmul", {"use_sr": False})]

    def test_transposed_matmul(self, native_host, monkeypatch):
        _install_ops(monkeypatch, native_host, matmul=lambda a, b, use_sr=False: a @ b)
        A, B = torch.randn(70, 100), torch.randn(30, 70)
        out = trntensor.einsum("ji,kj->ik", A, B)
        torch.testing.assert_close(out, A.T @ B.T)
        assert [c[0] for c in native_host] == ["matmul"]

    def test_einsum_bmm_routes_to_batched_matmul_op(self, native_host, monkeypatch):
        _install_ops(
            monkeypatch, native_host, batched_matmul=lambda a, b, use_sr=False: torch.bmm(a, b)
        )
        A, B = torch.randn(3, 40, 50), torch.randn(3, 50, 20)
        out = trntensor.einsum("bij,bjk->bik", A, B)
        torch.testing.assert_close(out, torch.bmm(A, B))
        assert [c[0] for c in native_host] == ["batched_matmul"]

    def test_precision_sr_passes_use_sr_and_warns_once(self, native_host, monkeypatch):
        _install_ops(monkeypatch, native_host, matmul=lambda a, b, use_sr=False: a @ b)
        monkeypatch.setattr(dispatch, "_sr_warning_emitted", False)
        monkeypatch.delenv(dispatch.SR_ENV_VAR, raising=False)
        A, B = torch.randn(128, 128), torch.randn(128, 128)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            trntensor.einsum("ij,jk->ik", A, B, precision="sr")
            trntensor.einsum("ij,jk->ik", A, B, precision="sr")
        assert native_host[0] == ("matmul", {"use_sr": True})
        assert len([w for w in rec if issubclass(w.category, RuntimeWarning)]) == 1

    def test_kahan_stays_on_host_fp64(self, native_host, monkeypatch):
        _install_ops(monkeypatch, native_host)  # any kernel launch would KeyError
        A, B = torch.randn(64, 64), torch.randn(64, 64)
        out = trntensor.einsum("ij,jk->ik", A, B, precision="kahan")
        torch.testing.assert_close(out, (A.double() @ B.double()).float())
        assert native_host == []

    def test_multi_einsum_batched_routes_to_batched_matmul(self, native_host, monkeypatch):
        _install_ops(
            monkeypatch, native_host, batched_matmul=lambda a, b, use_sr=False: torch.bmm(a, b)
        )
        A = torch.randn(64, 32)
        Bs = [torch.randn(32, 16) for _ in range(3)]
        outs = trntensor.multi_einsum(*[("ij,jk->ik", A, b) for b in Bs])
        for o, b in zip(outs, Bs, strict=True):
            torch.testing.assert_close(o, A @ b)
        assert [c[0] for c in native_host] == ["batched_matmul"]

    def test_multi_einsum_heterogeneous_routes_to_matmul(self, native_host, monkeypatch):
        _install_ops(monkeypatch, native_host, matmul=lambda a, b, use_sr=False: a @ b)
        A = torch.randn(64, 32)
        outs = trntensor.multi_einsum(
            ("ij,jk->ik", A, torch.randn(32, 16)), ("ij,jk->ik", A, torch.randn(32, 8))
        )
        assert [o.shape for o in outs] == [(64, 16), (64, 8)]
        assert [c[0] for c in native_host] == ["matmul", "matmul"]

    def test_ao_to_mo_transform_routes_to_trn2_op(self, native_host, monkeypatch):
        def ao_to_mo(eri, C_occ, C_vir):
            assert eri.shape[0] % 128 == 0 and eri.shape[2] % 128 == 0
            assert C_vir.shape[1] % 128 == 0
            return torch.einsum("mi,na,mnP->iaP", C_occ, C_vir, eri)

        _install_ops(monkeypatch, native_host, ao_to_mo_trn2=ao_to_mo)
        torch.manual_seed(0)
        eri, C_occ, C_vir = torch.randn(40, 40, 6), torch.randn(40, 5), torch.randn(40, 9)
        out = trntensor.ao_to_mo_transform(eri, C_occ, C_vir)
        assert out.shape == (5, 9, 6)
        torch.testing.assert_close(
            out, torch.einsum("mi,na,mnP->iaP", C_occ, C_vir, eri), atol=1e-4, rtol=1e-4
        )
        assert [c[0] for c in native_host] == ["ao_to_mo_trn2"]

    @pytest.mark.parametrize("pyscf_layout", [False, True])
    def test_packed_ao_to_mo_routes_to_packed_op(self, native_host, monkeypatch, pyscf_layout):
        """A 2-D eri reaches the packed op as (npair·NPC, TP) rows plus gather
        indices; replaying the kernel's batched gather on CPU rebuilds the
        padded full square, so the result matches the full transform."""
        from trntensor.nki._kernels import ao_to_mo_trn2_nub

        def packed_op(eri_v, img, C_occ, C_vir):
            npc, tp = img.shape[0], eri_v.shape[1]
            nbp, nub = C_occ.shape[0], ao_to_mo_trn2_nub(tp)
            assert img.dtype == torch.uint32 and img.shape == (npc, 128, nbp // 128 * nbp)
            assert nbp % 128 == 0 and C_vir.shape[1] % 128 == 0
            idx = img.view(torch.int32).long()
            full = torch.empty(nbp, nbp, npc * tp)
            for c in range(npc):
                for k in range(nbp // 128):
                    for v0 in range(0, nbp, nub):
                        blk = idx[c, :, k * nbp + v0 : k * nbp + v0 + nub]
                        rows = eri_v[blk.T.flatten()].reshape(128, nub, tp)
                        full[k * 128 : (k + 1) * 128, v0 : v0 + nub, c * tp : (c + 1) * tp] = rows
            return torch.einsum("mi,na,mnP->iaP", C_occ, C_vir, full)

        _install_ops(monkeypatch, native_host, ao_to_mo_trn2_packed=packed_op)
        torch.manual_seed(0)
        eri = torch.randn(40, 40, 6)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C_occ, C_vir = torch.randn(40, 5), torch.randn(40, 9)
        pk = trntensor.pack_tril(eri)
        out = trntensor.ao_to_mo_transform(pk.T.contiguous() if pyscf_layout else pk, C_occ, C_vir)
        assert out.shape == (5, 9, 6)
        torch.testing.assert_close(
            out, torch.einsum("mi,na,mnP->iaP", C_occ, C_vir, eri), atol=1e-4, rtol=1e-4
        )
        assert [c[0] for c in native_host] == ["ao_to_mo_trn2_packed"]

    @pytest.mark.parametrize(
        "nbasis,naux,nocc,nvir",
        [(40, 6, 5, 9), (130, 87, 131, 20), (200, 768, 7, 140), (60, 1031, 3, 50)],
    )
    def test_packed_blocked_ao_to_mo_replays_to_the_full_transform(
        self, native_host, monkeypatch, nbasis, naux, nocc, nvir
    ):
        """The blocked op (#112) gets (npair·NPC, TP) rows with TP dividing naux
        (no padding copy unless naux has no divisor in [64, 512]), NB/NUB index
        blocks of NKB·NUB columns and padded C_occ/C_vir; replaying its gathers
        on CPU rebuilds the square, so the result matches the full transform."""
        from trntensor.nki._kernels import ao_to_mo_blocked_nub, ao_to_mo_blocked_tp

        def blocked_op(eri_v, img, C_occ, C_vir):
            npc, nvb, tp = img.shape[0], img.shape[1], eri_v.shape[1]
            nbp, nocp = C_occ.shape
            nub = nbp // nvb
            assert img.dtype == torch.uint32 and img.shape == (npc, nvb, 128, nbp // 128 * nub)
            assert nub == ao_to_mo_blocked_nub(tp, nocp)
            assert nbp % 128 == 0 and C_vir.shape[1] % 128 == 0
            if nocp > 128 and npc % 2:
                assert nocp % 2 == 0  # the programs split the occupied index
            idx = img.view(torch.int32).long()
            full = torch.empty(nbp, nbp, npc * tp)
            for c in range(npc):
                for vb in range(nvb):
                    for k in range(nbp // 128):
                        blk = idx[c, vb, :, k * nub : (k + 1) * nub]
                        rows = eri_v[blk.T.flatten()].reshape(128, nub, tp)
                        full[
                            k * 128 : (k + 1) * 128,
                            vb * nub : (vb + 1) * nub,
                            c * tp : (c + 1) * tp,
                        ] = rows
            return torch.einsum("mi,na,mnP->iaP", C_occ, C_vir, full)

        monkeypatch.setenv("TRNTENSOR_AO_TO_MO_PACKED", "blocked")
        _install_ops(monkeypatch, native_host, ao_to_mo_trn2_packed_blocked=blocked_op)
        g = torch.Generator().manual_seed(nbasis)
        eri = torch.randn(nbasis, nbasis, naux, generator=g)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C_occ = torch.randn(nbasis, nocc, generator=g)
        C_vir = torch.randn(nbasis, nvir, generator=g)
        out = trntensor.ao_to_mo_transform(trntensor.pack_tril(eri), C_occ, C_vir)
        assert out.shape == (nocc, nvir, naux)
        want = torch.einsum("mi,na,mnP->iaP", C_occ.double(), C_vir.double(), eri.double())
        assert (out.double() - want).abs().max() <= 1e-5 * want.abs().max()
        assert [c[0] for c in native_host] == ["ao_to_mo_trn2_packed_blocked"]
        tp = ao_to_mo_blocked_tp(naux)
        assert tp == 0 or naux % tp == 0

    def test_packed_variant_choice(self, monkeypatch):
        """'auto' keeps the resident kernel where it fits and takes the blocked
        one beyond (n_ao 3508 needs 979 KiB resident, #112); fp32 only."""
        f32 = torch.float32
        assert dispatch._ao_to_mo_packed_variant(256, 32, 224, 512, f32) == "resident"
        assert dispatch._ao_to_mo_packed_variant(3508, 241, 3267, 87, f32) == "blocked"
        assert dispatch._ao_to_mo_packed_variant(1658, 161, 1497, 384, f32) == "blocked"
        assert dispatch._ao_to_mo_packed_variant(3508, 241, 3267, 87, torch.bfloat16) is None
        monkeypatch.setenv("TRNTENSOR_AO_TO_MO_PACKED", "blocked")
        assert dispatch._ao_to_mo_packed_variant(256, 32, 224, 512, f32) == "blocked"
        monkeypatch.setenv("TRNTENSOR_AO_TO_MO_PACKED", "resident")
        assert dispatch._ao_to_mo_packed_variant(3508, 241, 3267, 87, f32) == "resident"
        monkeypatch.setenv("TRNTENSOR_AO_TO_MO_PACKED", "nope")
        with pytest.raises(ValueError, match="TRNTENSOR_AO_TO_MO_PACKED"):
            dispatch._ao_to_mo_packed_variant(256, 32, 224, 512, f32)

    def test_packed_route_takes_the_blocked_kernel_past_the_resident_budget(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "meta")
        monkeypatch.setattr(dispatch, "_on_native_path", lambda: True)
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        n = 3508
        big = torch.empty(n * (n + 1) // 2, 87, device="meta")
        assert dispatch._ao_to_mo_route(big, 241, n - 241, n) == "trn2"
        assert dispatch._ao_to_mo_route(big.to(torch.bfloat16), 241, n - 241, n) == "aten"

    @pytest.mark.parametrize("nocc", [16, 161, 241, 600])
    @pytest.mark.parametrize("naux", [48, 87, 96, 384, 512, 768, 6064])
    def test_blocked_sbuf_does_not_grow_with_nao(self, nocc, naux):
        from trntensor.nki._kernels import ao_to_mo_blocked_sbuf_bytes, ao_to_mo_blocked_tp

        tp = ao_to_mo_blocked_tp(naux) or ao_to_mo_blocked_tp(-(-naux // 128) * 128)
        sizes = {ao_to_mo_blocked_sbuf_bytes(nocc, tp, nb) for nb in (1024, 2048, 3584, 8192)}
        assert len(sizes) == 1
        assert sizes.pop() <= dispatch._AO_TO_MO_SBUF_BUDGET

    @pytest.mark.parametrize(
        "nbasis,nbp,naux,tp,nub", [(200, 256, 87, 87, 8), (256, 256, 768, 384, 2)]
    )
    def test_blocked_gather_images_address_the_packed_rows(self, nbasis, nbp, naux, tp, nub):
        img = dispatch._tril_gather_images_blocked(nbasis, nbp, naux, tp, nub)
        idx = img.view(torch.int32).long()
        npc = naux // tp
        rows = dispatch._tril_rows(nbasis)
        assert idx.shape == (npc, nbp // nub, 128, nbp // 128 * nub)
        for c in (0, npc - 1):
            for vb in (0, nbp // nub - 1):
                for k in range(nbp // 128):
                    got = idx[c, vb, :, k * nub : (k + 1) * nub].T.flatten().reshape(128, nub)
                    mu = torch.arange(k * 128, (k + 1) * 128)[:, None].expand(128, nub)
                    nu = torch.arange(vb * nub, (vb + 1) * nub)[None, :].expand(128, nub)
                    ok = (mu < nbasis) & (nu < nbasis)
                    want = rows[mu.clamp(max=nbasis - 1), nu.clamp(max=nbasis - 1)] * npc + c
                    assert torch.equal(got[ok], want[ok])
                    assert torch.equal(got[~ok], torch.full_like(got[~ok], c))

    def test_packed_ao_to_mo_aten_route_unpacks(self, native_host, monkeypatch):
        monkeypatch.setenv("TRNTENSOR_AO_TO_MO", "aten")
        _install_ops(monkeypatch, native_host)  # any kernel launch would KeyError
        torch.manual_seed(0)
        eri = torch.randn(12, 12, 5)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C_occ, C_vir = torch.randn(12, 3), torch.randn(12, 9)
        out = trntensor.ao_to_mo_transform(trntensor.pack_tril(eri), C_occ, C_vir)
        torch.testing.assert_close(out, trntensor.ao_to_mo_transform(eri, C_occ, C_vir))
        assert native_host == []

    @pytest.mark.parametrize(
        "nbasis,naux,nocc,group,tp",
        [
            (40, 6, 5, 0, 0),
            (130, 30, 7, 0, 0),
            (40, 600, 6, 1, 0),
            (40, 600, 6, 1, 256),  # 256 + 256 + 88
            (40, 600, 6, 0, 512),  # 512 + 88 in one launch
            (40, 1100, 6, 2, 256),  # groups (0, 2), (2, 5): the 76 tail joins
        ],
    )
    def test_df_exchange_routes_to_the_two_ops(
        self, native_host, monkeypatch, nbasis, naux, nocc, group, tp
    ):
        """#60: replaying the half kernel's batched gather from the index
        images on CPU rebuilds Xt, and the SYRK stand-in's two partials add
        up to K, with chunks dividing naux or 128-multiple chunks and a
        short last one."""
        if tp:
            monkeypatch.setenv("TRNTENSOR_DF_K_TP", str(tp))

        _install_ops(
            monkeypatch,
            native_host,
            df_half_packed=_df_half_stand_in,
            df_exchange_syrk=_df_syrk_stand_in,
        )
        if group:  # one aux chunk per launch pair
            monkeypatch.setattr(dispatch, "df_group_chunks", lambda *a: group)
        g = torch.Generator().manual_seed(nbasis)
        eri = torch.randn(nbasis, nbasis, naux, generator=g)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C = torch.randn(nbasis, nocc, generator=g)
        out = trntensor.df_exchange(trntensor.pack_tril(eri), C, alpha=2.0)
        X = torch.einsum("li,lnP->inP", C, eri)
        ref = 2.0 * torch.einsum("imP,inP->mn", X, X)
        # fp32 sums of up to 600·nocc terms: compare against max |K|.
        assert float((out - ref).abs().max()) <= 1e-5 * float(ref.abs().max())
        tp_, nub, _nvc = _kernels.df_half_tiling(naux, -(-nbasis // 128) * 128, nocc + nocc % 2)
        assert tp_ == tp or not tp
        tp = tp_
        launches = len(_kernels.df_groups(naux, tp, group)) if group else 1
        assert [c[0] for c in native_host] == ["df_half_packed", "df_exchange_syrk"] * launches
        assert native_host[0][1]["nub"] == nub and native_host[0][1]["tp"] == tp
        assert native_host[-2][1]["tail"] == naux % tp

    @pytest.mark.parametrize(
        "nocc,naux,group",
        [
            (600, 6, 0),  # 2 column groups of 300
            (513, 30, 0),  # 2 of 258: three zero orbitals pad the second
            (1025, 6, 0),  # 3 of 342
            (600, 600, 1),  # 2 aux groups (one chunk each), 2 column groups per aux group
        ],
    )
    def test_df_exchange_column_groups_over_512_orbitals(
        self, native_host, monkeypatch, nocc, naux, group
    ):
        """#157: over 512 orbitals (one PSUM bank of X per aux tile in the half
        kernel) each aux group runs the launch pair once per column group of
        at most 512 even orbitals, in column order, chaining the SYRK's running
        partials; K is the reference K."""
        nbasis = 40
        seen = []

        def half(eri_v, img, C_occ, **kw):
            seen.append(C_occ)
            return _df_half_stand_in(eri_v, img, C_occ, **kw)

        _install_ops(
            monkeypatch, native_host, df_half_packed=half, df_exchange_syrk=_df_syrk_stand_in
        )
        if group:
            monkeypatch.setattr(dispatch, "df_group_chunks", lambda *a: group)
        g = torch.Generator().manual_seed(nocc + naux)
        eri = torch.randn(nbasis, nbasis, naux, generator=g)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C = torch.randn(nbasis, nocc, generator=g) / nocc**0.5
        out = trntensor.df_exchange(trntensor.pack_tril(eri), C, alpha=2.0)
        X = torch.einsum("li,lnP->inP", C.double(), eri.double())
        ref = 2.0 * torch.einsum("imP,inP->mn", X, X)
        assert float((out.double() - ref).abs().max()) <= 1e-5 * float(ref.abs().max())
        groups, width = dispatch._df_occ_groups(nocc)
        assert groups == -(-nocc // 512) > 1 and width % 2 == 0 and width <= 512
        tp, _nub, _nvc = _kernels.df_half_tiling(naux, 128, width)
        aux_groups = len(_kernels.df_groups(naux, tp, group)) if group else 1
        assert [c[0] for c in native_host] == ["df_half_packed", "df_exchange_syrk"] * (
            aux_groups * groups
        )
        assert all(c.shape == (128, width) and c.is_contiguous() for c in seen)
        # Column groups in order, the same for every aux group: C, then zeros.
        padded = torch.zeros(128, groups * width)
        padded[:nbasis, :nocc] = C
        for a in range(aux_groups):
            assert torch.equal(torch.cat(seen[a * groups : (a + 1) * groups], dim=1), padded)

    def test_df_exchange_auto_over_512_orbitals_runs_the_column_groups(
        self, native_host, monkeypatch
    ):
        """#158: under "auto" a device-resident call over 512 orbitals runs the
        kernels in column groups (measured on Trn2: faster than the blocked
        aten route, less memory, bitwise repeatable), with no warning under
        TRNTENSOR_REQUIRE_NKI=1. TRNTENSOR_DF_EXCHANGE=aten still opts out."""
        _install_ops(
            monkeypatch,
            native_host,
            df_half_packed=_df_half_stand_in,
            df_exchange_syrk=_df_syrk_stand_in,
        )
        monkeypatch.setattr(dispatch, "_backend", "auto")
        monkeypatch.setattr(dispatch, "_df_exchange_limit_noted", set())
        monkeypatch.setenv("TRNTENSOR_REQUIRE_NKI", "1")
        g = torch.Generator().manual_seed(7)
        eri = torch.randn(40, 40, 20, generator=g)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C = torch.randn(40, 600, generator=g) / 600**0.5  # 600·40²·20 MACs: over 1e7
        B = trntensor.pack_tril(eri)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = trntensor.df_exchange(B, C, alpha=2.0)
            again = trntensor.df_exchange(B, C, alpha=2.0)
        assert [c[0] for c in native_host] == ["df_half_packed", "df_exchange_syrk"] * 4
        assert torch.equal(out, again)
        X = torch.einsum("li,lnP->inP", C.double(), eri.double())
        ref = 2.0 * torch.einsum("imP,inP->mn", X, X)
        assert float((out.double() - ref).abs().max()) <= 1e-5 * float(ref.abs().max())
        native_host.clear()
        monkeypatch.setenv("TRNTENSOR_DF_EXCHANGE", "aten")
        opt_out = trntensor.df_exchange(B, C, alpha=2.0)
        assert native_host == []
        assert float((opt_out.double() - ref).abs().max()) <= 1e-5 * float(ref.abs().max())

    @pytest.mark.parametrize("nbasis", [30, 40])
    def test_df_coulomb_routes_to_the_two_ops(self, native_host, monkeypatch, nbasis):
        """The kernels take 2·(npair // 256) full row tiles; the leftover rows
        go through aten, and the result matches the reference J."""

        def d_op(B, pw):
            rows = (B.shape[0] // 256) * 256
            d = B[:rows].T @ pw[:rows, 0]
            return torch.stack([0.5 * d, 0.5 * d])[:, None, :]

        def j_op(B, d_b):
            rows = (B.shape[0] // 256) * 256
            assert d_b.shape == (128, B.shape[1])
            return (B[:rows] @ d_b[0]).reshape(-1, 128).T

        _install_ops(monkeypatch, native_host, df_coulomb_d=d_op, df_coulomb_j=j_op)
        g = torch.Generator().manual_seed(nbasis)
        eri = torch.randn(nbasis, nbasis, 9, generator=g)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        D = torch.randn(nbasis, nbasis, generator=g)
        D = D + D.T
        J = trntensor.df_coulomb(trntensor.pack_tril(eri), D)
        ref = torch.einsum("mnP,P->mn", eri, torch.einsum("lsP,ls->P", eri, D))
        torch.testing.assert_close(J, ref, atol=1e-3, rtol=1e-4)
        assert [c[0] for c in native_host] == ["df_coulomb_d", "df_coulomb_j"]

    def test_df_coulomb_float64_runs_the_kernels_in_fp32(self, native_host, monkeypatch):
        """A float64 B reached the fp32 kernels as is (inf on Trn2); under
        explicit NKI it is now computed in fp32 and J comes back float64, as
        on the aten path. (Under TRNTENSOR_REQUIRE_NKI=1 it raises, #92.)"""
        _explicit_nki_no_require(monkeypatch)

        def d_op(B, pw):
            assert B.dtype == pw.dtype == torch.float32
            rows = (B.shape[0] // 256) * 256
            d = B[:rows].T @ pw[:rows, 0]
            return torch.stack([0.5 * d, 0.5 * d])[:, None, :]

        def j_op(B, d_b):
            assert B.dtype == d_b.dtype == torch.float32
            rows = (B.shape[0] // 256) * 256
            return (B[:rows] @ d_b[0]).reshape(-1, 128).T

        _install_ops(monkeypatch, native_host, df_coulomb_d=d_op, df_coulomb_j=j_op)
        g = torch.Generator().manual_seed(3)
        eri = torch.randn(40, 40, 9, generator=g, dtype=torch.float64)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        D = torch.randn(40, 40, generator=g, dtype=torch.float64)
        D = D + D.T
        with pytest.warns(UserWarning, match="fp32 accuracy"):
            J = trntensor.df_coulomb(trntensor.pack_tril(eri), D)
        ref = torch.einsum("mnP,P->mn", eri, torch.einsum("lsP,ls->P", eri, D))
        assert J.dtype == torch.float64
        torch.testing.assert_close(J, ref, atol=1e-3, rtol=1e-4)
        assert [c[0] for c in native_host] == ["df_coulomb_d", "df_coulomb_j"]

    def test_df_coulomb_route(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "meta")
        big = torch.empty(31375, 1206, device="meta")
        assert dispatch._df_coulomb_route(big) == "trn2"
        assert dispatch._df_coulomb_route(torch.empty(31375, 1206)) == "aten"
        assert dispatch._df_coulomb_route(torch.empty(300, 116, device="meta")) == "aten"
        assert dispatch._df_coulomb_route(torch.empty(200, 116, device="meta")) == "aten"
        monkeypatch.setenv("TRNTENSOR_DF_COULOMB", "trn2")
        assert dispatch._df_coulomb_route(torch.empty(300, 116, device="meta")) == "trn2"

    def test_df_exchange_aten_route_skips_the_kernels(self, native_host, monkeypatch):
        monkeypatch.setenv("TRNTENSOR_DF_EXCHANGE", "aten")
        _install_ops(monkeypatch, native_host)
        eri = torch.randn(12, 12, 5)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C = torch.randn(12, 3)
        X = torch.einsum("li,lnP->inP", C, eri)
        out = trntensor.df_exchange(trntensor.pack_tril(eri), C)
        torch.testing.assert_close(out, torch.einsum("imP,inP->mn", X, X), atol=1e-4, rtol=1e-4)
        assert native_host == []

    def test_df_exchange_route(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "meta")
        npair = 256 * 257 // 2
        dev = torch.empty(npair, 1206, device="meta")
        assert dispatch._df_exchange_route(dev, 41, 256) == "trn2"
        assert dispatch._df_exchange_route(torch.empty(npair, 1206), 41, 256) == "aten"
        assert dispatch._df_exchange_route(dev, 513, 256) == "trn2"  # column groups (#158)
        # Empty aux or occupied dim: aten (df_half_tiling raised ZeroDivisionError).
        assert dispatch._df_exchange_route(torch.empty(npair, 0, device="meta"), 41, 256) == "aten"
        assert dispatch._df_exchange_route(dev, 0, 256) == "aten"
        monkeypatch.setenv("TRNTENSOR_DF_EXCHANGE", "aten")
        assert dispatch._df_exchange_route(dev, 41, 256) == "aten"
        monkeypatch.setenv("TRNTENSOR_DF_EXCHANGE", "bogus")
        with pytest.raises(ValueError):
            dispatch._df_exchange_route(dev, 41, 256)

    def _route_setup(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "meta")
        monkeypatch.setattr(dispatch, "_backend", "auto")
        monkeypatch.setattr(dispatch, "_REQUIRE_NKI", False)
        monkeypatch.setattr(dispatch, "_df_exchange_limit_noted", set())
        for var in ("TRNTENSOR_FORCE_BACKEND", "TRNTENSOR_REQUIRE_NKI", "TRNTENSOR_DF_EXCHANGE"):
            monkeypatch.delenv(var, raising=False)

    def test_df_exchange_route_over_512_orbitals(self, monkeypatch):
        """#158: "auto" takes the kernels above 512 orbitals too, in column
        groups, as set_backend("nki") and TRNTENSOR_DF_EXCHANGE=trn2 do;
        TRNTENSOR_DF_EXCHANGE=aten opts out."""
        self._route_setup(monkeypatch)
        npair = 256 * 257 // 2
        dev = torch.empty(npair, 1206, device="meta")
        assert dispatch._df_exchange_route(dev, 512, 256) == "trn2"
        assert dispatch._df_exchange_route(dev, 730, 256) == "trn2"
        assert dispatch._df_exchange_route(dev, 2000, 256) == "trn2"
        monkeypatch.setenv("TRNTENSOR_DF_EXCHANGE", "aten")
        assert dispatch._df_exchange_route(dev, 730, 256) == "aten"
        monkeypatch.setenv("TRNTENSOR_DF_EXCHANGE", "trn2")
        assert dispatch._df_exchange_route(dev, 730, 256) == "trn2"
        monkeypatch.delenv("TRNTENSOR_DF_EXCHANGE")
        monkeypatch.setattr(dispatch, "_backend", "nki")
        assert dispatch._df_exchange_route(dev, 730, 256) == "trn2"
        assert dispatch._df_exchange_route(dev, 2000, 256) == "trn2"

    @pytest.mark.parametrize(
        "nocc,groups,width",
        [
            (1, 1, 2),
            (121, 1, 122),
            (511, 1, 512),
            (512, 1, 512),
            (513, 2, 258),
            (730, 2, 366),
            (1024, 2, 512),
            (1025, 3, 342),
        ],
    )
    def test_df_occ_groups(self, nocc, groups, width):
        """Fewest groups of at most 512 even orbitals; up to 512 the one launch
        width of before (nocc rounded up to even)."""
        assert dispatch._df_occ_groups(nocc) == (groups, width)
        assert 0 <= groups * width - nocc < 2 * groups

    def test_df_exchange_limits_warn_under_require_nki(self, monkeypatch):
        """#157: TRNTENSOR_REQUIRE_NKI=1 reports a call that "auto" would give
        the kernels but a limit sends to aten (once per shape, a warning: no
        kernel failed). Calls the kernels would not take anyway stay silent.
        Over 512 orbitals is no longer such a limit (#158)."""
        self._route_setup(monkeypatch)
        npair = 256 * 257 // 2
        dev = torch.empty(npair, 1206, device="meta")
        monkeypatch.setenv("TRNTENSOR_REQUIRE_NKI", "1")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert dispatch._df_exchange_route(dev, 730, 256) == "trn2"  # column groups
            # Host B, or below the size threshold: "auto" gives these aten anyway.
            assert dispatch._df_exchange_route(torch.empty(npair, 1206), 731, 256) == "aten"
            small = torch.empty(300, 2, device="meta")
            assert dispatch._df_exchange_route(small, 600, 24) == "aten"
        monkeypatch.setattr(dispatch, "df_half_tiling", lambda *a, **k: None)
        with pytest.warns(UserWarning, match="no df_half_packed_kernel tiling fits naux=1206"):
            assert dispatch._df_exchange_route(dev, 41, 256) == "aten"
        monkeypatch.setattr(dispatch, "_backend", "nki")
        with pytest.warns(UserWarning, match="no df_half_packed_kernel tiling"):
            assert dispatch._df_exchange_route(torch.empty(npair, 600), 41, 256) == "aten"

    @pytest.mark.parametrize(
        "naux,nb,nocc", [(1206, 256, 41), (2366, 512, 81), (4686, 1024, 161), (768, 256, 32)]
    )
    def test_df_half_tiling_fits_with_fewest_aux_tiles(self, naux, nb, nocc):
        tp, nub, nvc = _kernels.df_half_tiling(naux, nb, nocc)
        assert tp <= 512 and nb % nvc == 0 and nvc % nub == 0
        assert naux % tp == 0 or tp % 128 == 0
        assert _kernels.df_half_sbuf_bytes(nb, nocc, tp, nub, nvc) <= _kernels.DF_K_SBUF_BUDGET
        npc = -(-naux // tp)
        g = _kernels.df_group_chunks(npc, nb, tp, nub, nvc)
        assert 1 <= g <= npc
        # These shapes reach the fewest possible SYRK aux tiles.
        assert _kernels.df_syrk_tiles(naux, tp, g) == -(-naux // 128)

    def test_df_half_tiling_index_range_and_override(self, monkeypatch):
        # 4686 = 2·3·11·71: 256 chunks with a 78 tail give the minimum 37
        # SYRK aux tiles; the divisor 213 (2 chunks per group) needs 44.
        assert _kernels.df_half_tiling(4686, 1024, 162) == (256, 8, 16)
        assert _kernels.df_syrk_tiles(4686, 213, 2) == 44
        assert _kernels.df_syrk_tiles(4686, 256, 2) == 37
        # 2366 = 6·338 + 338: the divisor already reaches 19, so no tail.
        assert _kernels.df_half_tiling(2366, 512, 82) == (338, 8, 32)
        # Gather indices npair·naux / gcd(naux, tp) must fit 31 bits.
        tp = _kernels.df_half_tiling(4686, 1024, 162, npair=10**6)[0]
        assert 10**6 * 4686 // math.gcd(4686, tp) < 2**31
        monkeypatch.setenv("TRNTENSOR_DF_K_TP", "213")
        assert _kernels.df_half_tiling(4686, 1024, 162)[0] == 213

    def test_df_groups_cover_the_chunks_and_absorb_a_lone_tail(self):
        # 4686 = 18·256 + 78: groups of 2, the short chunk joins the last.
        groups = _kernels.df_groups(4686, 256, 2)
        assert groups[0] == (0, 2) and groups[-1] == (16, 19) and len(groups) == 9
        assert _kernels.df_groups(2366, 338, 6) == [(0, 6), (6, 7)]  # full last chunk
        assert _kernels.df_groups(1100, 512, 2) == [(0, 3)]
        assert _kernels.df_groups(600, 512, 1) == [(0, 2)]
        for naux, tp, grp in ((4686, 256, 2), (1206, 201, 6), (700, 128, 3)):
            groups = _kernels.df_groups(naux, tp, grp)
            assert groups[0][0] == 0 and groups[-1][1] == -(-naux // tp)
            assert all(a[1] == b[0] for a, b in zip(groups[:-1], groups[1:], strict=True))

    @pytest.mark.parametrize("nb,banks", [(128, 6), (512, 6), (1024, 6), (1024, 2), (2048, 8)])
    def test_df_exchange_blocks_cover_the_upper_triangle(self, nb, banks):
        passes = _kernels.df_exchange_blocks(nb, banks)
        cover = torch.zeros(nb // 128, nb // 128, dtype=torch.int64)
        for blocks in passes:
            assert 1 <= len(blocks) <= banks
            for m, v0, w in blocks:
                assert v0 >= 128 * m and w <= 512 and v0 + w <= nb
                cover[m, v0 // 128 : (v0 + w) // 128] += 1
        assert torch.equal(cover, torch.triu(torch.ones_like(cover)))

    def test_ao_to_mo_transform_legacy_routes_and_slices(self, native_host, monkeypatch):
        monkeypatch.setenv("TRNTENSOR_AO_TO_MO", "legacy")
        monkeypatch.setattr(dispatch, "_native_kernel_deprecations_emitted", set())

        def ao_to_mo(eri, C_occ, C_vir):
            return torch.einsum("mi,na,mnP->iaP", C_occ, C_vir, eri)

        _install_ops(monkeypatch, native_host, ao_to_mo_transform=ao_to_mo)
        torch.manual_seed(0)
        eri, C_occ, C_vir = torch.randn(40, 40, 6), torch.randn(40, 5), torch.randn(40, 9)
        with pytest.warns(FutureWarning, match="deprecated on the native"):
            out = trntensor.ao_to_mo_transform(eri, C_occ, C_vir)
        torch.testing.assert_close(
            out, torch.einsum("mi,na,mnP->iaP", C_occ, C_vir, eri), atol=1e-4, rtol=1e-4
        )
        assert [c[0] for c in native_host] == ["ao_to_mo_transform"]

    def test_mp2_energy_routes_to_row_op(self, native_host, monkeypatch):
        from trntensor.quantum import _cpu_mp2_energy

        def row(bt_i, Bw, eps_occ_i, eps_occ_w, eps_vir_col, eps_vir_row):
            # Torch stand-in: per-partition partials (128, ND), all in row 0.
            out = torch.zeros(128, Bw.shape[0])
            for d in range(Bw.shape[0]):
                T = bt_i.T @ Bw[d]
                denom = eps_occ_i[0, 0] + eps_occ_w[0, d] - eps_vir_col - eps_vir_row
                out[0, d] = (T * (2 * T - T.T) / denom).sum()
            return out

        _install_ops(monkeypatch, native_host, mp2_energy_row=row)
        torch.manual_seed(1)
        nocc, nvir, naux = 5, 7, 10
        B = torch.randn(nocc, nvir, naux) * 0.1
        eps_occ = -torch.rand(nocc) - 0.5
        eps_vir = torch.rand(nvir) + 0.1
        e = trntensor.mp2_energy(B, eps_occ, eps_vir)
        torch.testing.assert_close(e, _cpu_mp2_energy(B, eps_occ, eps_vir), atol=1e-5, rtol=1e-4)
        assert [c[0] for c in native_host] == ["mp2_energy_row"] * nocc

    @pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
    def test_mp2_energy_row_op_keeps_caller_dtype(self, native_host, monkeypatch, dtype):
        """The row kernel computes in fp32; the energy comes back in the
        caller's dtype, as on the aten path (fp32 through 0.22.0)."""
        from trntensor.quantum import _cpu_mp2_energy

        def row(bt_i, Bw, eps_occ_i, eps_occ_w, eps_vir_col, eps_vir_row):
            out = torch.zeros(128, Bw.shape[0])
            for d in range(Bw.shape[0]):
                T = bt_i.T @ Bw[d]
                denom = eps_occ_i[0, 0] + eps_occ_w[0, d] - eps_vir_col - eps_vir_row
                out[0, d] = (T * (2 * T - T.T) / denom).sum()
            return out

        if dtype == torch.float64:
            _explicit_nki_no_require(monkeypatch)  # REQUIRE_NKI refuses float64 (#92)
        _install_ops(monkeypatch, native_host, mp2_energy_row=row)
        g = torch.Generator().manual_seed(2)
        B = (torch.randn(4, 6, 8, generator=g) * 0.1).to(dtype)
        eps_occ = (-torch.rand(4, generator=g) - 0.5).to(dtype)
        eps_vir = (torch.rand(6, generator=g) + 0.1).to(dtype)
        e = trntensor.mp2_energy(B, eps_occ, eps_vir)
        assert e.dtype == dtype
        assert [c[0] for c in native_host] == ["mp2_energy_row"] * 4
        ref = _cpu_mp2_energy(B.double(), eps_occ.double(), eps_vir.double())
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(e.double(), ref, atol=tol, rtol=tol)

    def test_mp2_energy_legacy_routes_to_op(self, native_host, monkeypatch):
        from trntensor.quantum import _cpu_mp2_energy

        monkeypatch.setenv("TRNTENSOR_MP2_ENERGY", "legacy")
        monkeypatch.setattr(dispatch, "_native_kernel_deprecations_emitted", set())

        def mp2(B_T, eps_occ_b, eps_vir, eps_vir_b):
            # Torch stand-in on the kernel's padded, transposed layout.
            B = B_T.transpose(1, 2)
            eo, ev = eps_occ_b[0], eps_vir[:, 0]
            nocc = B.shape[0]
            partial = torch.zeros(nocc, nocc)
            for i in range(nocc):
                for j in range(nocc):
                    T = B[i] @ B[j].T
                    denom = eo[i] + eo[j] - ev[:, None] - ev[None, :]
                    partial[i, j] = (T * (2 * T - T.T) / denom).sum()
            return partial

        _install_ops(monkeypatch, native_host, mp2_energy=mp2)
        torch.manual_seed(1)
        nocc, nvir, naux = 3, 7, 10
        B = torch.randn(nocc, nvir, naux) * 0.1
        eps_occ = -torch.rand(nocc) - 0.5
        eps_vir = torch.rand(nvir) + 0.1
        with pytest.warns(FutureWarning, match="deprecated on the native"):
            e = trntensor.mp2_energy(B, eps_occ, eps_vir)
        torch.testing.assert_close(e, _cpu_mp2_energy(B, eps_occ, eps_vir), atol=1e-5, rtol=1e-4)
        assert [c[0] for c in native_host] == ["mp2_energy"]


class TestPathAwareThresholds:
    def _cpu_ops(self):
        return torch.empty(2, 2), torch.empty(2, 2)

    def test_native_uses_native_thresholds(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        assert dispatch._min_nki_flops(*self._cpu_ops()) == dispatch._MIN_NKI_FLOPS_NATIVE
        assert dispatch._nki_flop_threshold(pinned=True) == dispatch._MIN_NKI_FLOPS_NATIVE_PINNED

    def test_native_pinned_means_on_neuron_device(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")  # CPU stands in for neuron
        assert dispatch._min_nki_flops(*self._cpu_ops()) == dispatch._MIN_NKI_FLOPS_NATIVE_PINNED

    def test_xla_keeps_xla_thresholds(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        assert dispatch._min_nki_flops(*self._cpu_ops()) == dispatch._MIN_NKI_FLOPS
        assert dispatch._nki_flop_threshold(pinned=True) == dispatch._MIN_NKI_FLOPS_PINNED

    def test_simulator_keeps_xla_thresholds(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: True)
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        assert dispatch._min_nki_flops(*self._cpu_ops()) == dispatch._MIN_NKI_FLOPS

    def test_xla_defaults_unchanged(self, monkeypatch, tmp_path):
        for v in (
            "TRNTENSOR_MIN_NKI_FLOPS",
            "TRNTENSOR_MIN_NKI_FLOPS_PINNED",
            "TRNTENSOR_MIN_NKI_FLOPS_NATIVE",
            "TRNTENSOR_MIN_NKI_FLOPS_NATIVE_PINNED",
        ):
            monkeypatch.delenv(v, raising=False)
        monkeypatch.setenv("TRNTENSOR_AUTOTUNE_CACHE", str(tmp_path / "missing.json"))
        assert dispatch._load_min_nki_flops() == (2_000_000_000, 1_000_000_000)
        # Measured on Trn2 (#41): offload host work from 500 M multiply-adds;
        # the NKI kernels never beat aten on the device.
        assert dispatch._load_min_nki_flops_native() == (500_000_000, dispatch.NKI_NEVER)

    def test_never_parses(self, monkeypatch, tmp_path):
        cache = tmp_path / "threshold.json"
        cache.write_text('{"trntensor_min_nki_flops_native_pinned": "never"}')
        monkeypatch.setenv("TRNTENSOR_AUTOTUNE_CACHE", str(cache))
        monkeypatch.delenv("TRNTENSOR_MIN_NKI_FLOPS_NATIVE_PINNED", raising=False)
        monkeypatch.setenv("TRNTENSOR_MIN_NKI_FLOPS_NATIVE", "inf")
        assert dispatch._load_min_nki_flops_native() == (dispatch.NKI_NEVER, dispatch.NKI_NEVER)

    def test_native_env_and_cache_overrides(self, monkeypatch, tmp_path):
        cache = tmp_path / "threshold.json"
        cache.write_text(
            '{"trntensor_min_nki_flops": 3000, "trntensor_min_nki_flops_native": 500,'
            ' "trntensor_min_nki_flops_native_pinned": 50}'
        )
        monkeypatch.setenv("TRNTENSOR_AUTOTUNE_CACHE", str(cache))
        monkeypatch.delenv("TRNTENSOR_MIN_NKI_FLOPS", raising=False)
        monkeypatch.delenv("TRNTENSOR_MIN_NKI_FLOPS_PINNED", raising=False)
        monkeypatch.delenv("TRNTENSOR_MIN_NKI_FLOPS_NATIVE", raising=False)
        monkeypatch.setenv("TRNTENSOR_MIN_NKI_FLOPS_NATIVE_PINNED", "7")
        assert dispatch._load_min_nki_flops() == (3000, 1_000_000_000)
        assert dispatch._load_min_nki_flops_native() == (500, 7)

    def test_plan_backend_uses_native_threshold(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_MIN_NKI_FLOPS", 10**12)
        monkeypatch.setattr(dispatch, "_MIN_NKI_FLOPS_NATIVE", 64**3)
        monkeypatch.setattr(dispatch, "_MIN_NKI_FLOPS_NATIVE_PINNED", 64**3)
        plan = trntensor.plan_contraction("ij,jk->ik", torch.empty(64, 64), torch.empty(64, 64))
        assert plan.backend == "nki"
        # Default pinned threshold (NKI never beats aten): offload is aten.
        trntensor.clear_plan_cache()
        monkeypatch.setattr(dispatch, "_MIN_NKI_FLOPS_NATIVE_PINNED", dispatch.NKI_NEVER)
        plan = trntensor.plan_contraction("ij,jk->ik", torch.empty(64, 64), torch.empty(64, 64))
        assert plan.backend == "pytorch"


class TestNativeRoute:
    """Executor choice on the native path (_route), measured policy (#41)."""

    @pytest.fixture(autouse=True)
    def _native(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_MIN_NKI_FLOPS_NATIVE", 1000)
        monkeypatch.setattr(dispatch, "_MIN_NKI_FLOPS_NATIVE_PINNED", dispatch.NKI_NEVER)

    def test_host_small_stays_on_host(self):
        assert dispatch._route(999, pinned=False) == "host"

    def test_host_large_offloads_to_aten(self):
        assert dispatch._route(1000, pinned=False) == "aten"
        assert dispatch._route(10**15, pinned=False) == "aten"

    def test_device_operands_run_aten_on_device(self):
        assert dispatch._route(10**15, pinned=True) == "host"

    def test_pinned_threshold_reenables_nki(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_MIN_NKI_FLOPS_NATIVE_PINNED", 5000)
        assert dispatch._route(5000, pinned=True) == "nki"
        assert dispatch._route(4999, pinned=True) == "host"
        assert dispatch._route(5000, pinned=False) == "nki"
        assert dispatch._route(4999, pinned=False) == "aten"

    def test_xla_path_unchanged(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        assert dispatch._route(dispatch._MIN_NKI_FLOPS, pinned=False) == "nki"
        assert dispatch._route(dispatch._MIN_NKI_FLOPS - 1, pinned=False) == "host"

    def test_matmul_offload_uses_aten_not_kernel(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "meta")

        def no_launch(*a, **k):
            raise AssertionError("NKI kernel must not launch below the pinned threshold")

        monkeypatch.setattr(dispatch, "_launch", no_launch)
        moved = []
        monkeypatch.setattr(dispatch, "_aten_on_device", lambda fn, *t: moved.append(fn) or fn(*t))
        A, B = torch.randn(16, 16), torch.randn(16, 16)
        torch.testing.assert_close(dispatch.nki_matmul(A, B), A @ B)
        torch.testing.assert_close(
            dispatch.nki_batched_matmul(A[None], B[None]), torch.bmm(A[None], B[None])
        )
        assert moved == [dispatch._neuron_matmul, dispatch._neuron_bmm]

    def test_fused_quantum_kernels_off_under_auto(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_backend", "auto")
        monkeypatch.delenv("TRNTENSOR_FORCE_BACKEND", raising=False)
        assert dispatch._use_fused_kernel() is False
        monkeypatch.setattr(dispatch, "_backend", "nki")
        assert dispatch._use_fused_kernel() is True
        monkeypatch.setattr(dispatch, "_backend", "auto")
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        assert dispatch._use_fused_kernel() is True


class TestNativeKernelRetirement:
    """#51: native policy for the matmul/bmm/AO→MO kernels and the MP2 row kernel."""

    @pytest.fixture(autouse=True)
    def _native(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_native_kernel_deprecations_emitted", set())
        monkeypatch.setattr(dispatch, "_native_kernel_failed", set())
        monkeypatch.setattr(dispatch, "_gc_may_free", True)
        monkeypatch.setattr(dispatch, "_backend", "auto")
        monkeypatch.delenv("TRNTENSOR_FORCE_BACKEND", raising=False)
        monkeypatch.delenv("TRNTENSOR_MP2_ENERGY", raising=False)

    def _forced_matmul(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_backend", "nki")
        monkeypatch.setattr(dispatch, "_MIN_NKI_FLOPS_NATIVE", 0)
        monkeypatch.setattr(dispatch, "_MIN_NKI_FLOPS_NATIVE_PINNED", 0)
        monkeypatch.setattr(dispatch, "_launch", lambda k, name, a, b, **kw: a @ b)
        for name in ("matmul_kernel", "batched_matmul_kernel"):
            monkeypatch.setattr(_kernels, name, None, raising=False)

    def test_forced_native_matmul_warns_once(self, monkeypatch):
        self._forced_matmul(monkeypatch)
        A, B = torch.randn(128, 128), torch.randn(128, 128)
        with pytest.warns(FutureWarning, match="matmul kernel is deprecated"):
            dispatch.nki_matmul(A, B)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dispatch.nki_matmul(A, B)
        with pytest.warns(FutureWarning, match="batched_matmul kernel is deprecated"):
            dispatch.nki_batched_matmul(A[None], B[None])

    def test_xla_matmul_does_not_warn(self, monkeypatch):
        self._forced_matmul(monkeypatch)
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dispatch.nki_matmul(torch.randn(128, 128), torch.randn(128, 128))

    def test_mp2_route_auto_by_row_work(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "meta")
        small = torch.empty(16, 128, 512, device="meta")
        large = torch.empty(64, 448, 1536, device="meta")
        assert dispatch._mp2_energy_route(small) == "aten"
        assert dispatch._mp2_energy_route(large) == "rows"
        # Host B stays on aten under auto.
        assert dispatch._mp2_energy_route(torch.empty(64, 448, 1536)) == "aten"
        # Forced NKI: the row kernel whenever it fits in SBUF.
        monkeypatch.setattr(dispatch, "_backend", "nki")
        assert dispatch._mp2_energy_route(small) == "rows"
        too_big = torch.empty(8, 1024, 4096, device="meta")
        assert dispatch._mp2_row_dims(*too_big.shape)["sbuf_bytes"] > dispatch._MP2_ROW_SBUF_BUDGET
        assert dispatch._mp2_energy_route(too_big) == "aten"

    def test_mp2_route_env_override_and_xla(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        B = torch.empty(4, 8, 8)
        monkeypatch.setenv("TRNTENSOR_MP2_ENERGY", "legacy")
        assert dispatch._mp2_energy_route(B) == "legacy"
        monkeypatch.setenv("TRNTENSOR_MP2_ENERGY", "bogus")
        with pytest.raises(ValueError, match="TRNTENSOR_MP2_ENERGY"):
            dispatch._mp2_energy_route(B)
        monkeypatch.delenv("TRNTENSOR_MP2_ENERGY")
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        assert dispatch._mp2_energy_route(B) == "legacy"
        monkeypatch.setattr(dispatch, "_use_nki", lambda: False)
        assert dispatch._mp2_energy_route(B) == "aten"

    def test_failed_kernel_shape_falls_back_and_is_remembered(self, monkeypatch):
        from trntensor.quantum import _cpu_mp2_energy

        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
        monkeypatch.setattr(dispatch, "_MP2_ROW_MIN_ROW_FLOP", 0)
        monkeypatch.delenv("TRNTENSOR_REQUIRE_NKI", raising=False)
        attempts = []

        def oom(*a, **k):
            attempts.append(1)
            raise RuntimeError("NRT_RESOURCE")

        monkeypatch.setattr(dispatch, "_nki_mp2_energy_rows", oom)
        B = torch.randn(4, 8, 16) * 0.1
        eo, ev = -torch.rand(4) - 1.0, torch.rand(8) + 0.5
        for _ in range(3):
            torch.testing.assert_close(trntensor.mp2_energy(B, eo, ev), _cpu_mp2_energy(B, eo, ev))
        assert attempts == [1]
        assert dispatch._mp2_energy_route(B) == "aten"

    def test_mp2_route_needs_device_room_under_auto(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "meta")
        large = torch.empty(64, 448, 1536, device="meta")
        monkeypatch.setattr(dispatch, "_device_has_room", lambda dev, n: False)
        assert dispatch._mp2_energy_route(large) == "aten"
        monkeypatch.setattr(dispatch, "_backend", "nki")
        assert dispatch._mp2_energy_route(large) == "rows"

    def test_device_has_room_reads_allocated_memory(self, monkeypatch):
        import types as _t

        fake = _t.SimpleNamespace(
            current_device=lambda: 0,
            get_device_properties=lambda i: _t.SimpleNamespace(total_memory=24 * 2**30),
            memory_allocated=lambda i: 20 * 2**30,
        )
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "fakedev")
        monkeypatch.setattr(torch, "fakedev", fake, raising=False)
        dev = torch.device("cpu")
        assert dispatch._device_has_room(dev, 2**30) is True
        assert dispatch._device_has_room(dev, 2 * 2**30) is False
        # After a gc pass that freed nothing, later refusals skip the pass.
        assert dispatch._gc_may_free is False
        import gc as _gc

        collected = []
        monkeypatch.setattr(_gc, "collect", lambda: collected.append(1))
        assert dispatch._device_has_room(dev, 2 * 2**30) is False
        assert collected == []
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "nosuchdev")
        assert dispatch._device_has_room(dev, 10**15) is True

    def test_ao_to_mo_route(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "meta")
        small = torch.empty(128, 128, 256, device="meta")
        large = torch.empty(256, 256, 512, device="meta")
        assert dispatch._ao_to_mo_route(small, 16, 112) == "aten"
        assert dispatch._ao_to_mo_route(large, 32, 224) == "trn2"
        assert dispatch._ao_to_mo_route(torch.empty(256, 256, 512), 32, 224) == "aten"
        # nocc > 128 runs occupied blocks in the kernel (#80).
        assert dispatch._ao_to_mo_route(large, 129, 127) == "trn2"
        assert dispatch._ao_to_mo_route(torch.empty(512, 512, 1024, device="meta"), 384, 128) == (
            "trn2"
        )
        huge = torch.empty(4096, 4096, 512, device="meta")
        assert dispatch._ao_to_mo_route(huge, 32, 4000) == "aten"  # SBUF
        # A full eri that would need a padded copy stays on aten (#80) ...
        assert dispatch._ao_to_mo_route(torch.empty(300, 300, 700, device="meta"), 100, 200) == (
            "aten"
        )
        assert dispatch._ao_to_mo_route(torch.empty(384, 384, 700, device="meta"), 129, 255) == (
            "aten"
        )
        assert dispatch._ao_to_mo_route(torch.empty(384, 384, 768, device="meta"), 129, 255) == (
            "trn2"
        )
        monkeypatch.setattr(dispatch, "_backend", "nki")
        assert dispatch._ao_to_mo_route(small, 16, 112) == "trn2"
        monkeypatch.setenv("TRNTENSOR_AO_TO_MO", "legacy")
        assert dispatch._ao_to_mo_route(small, 16, 112) == "legacy"

    def test_ao_to_mo_route_packed(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "meta")
        npair = 256 * 257 // 2
        large = torch.empty(npair, 512, device="meta")
        assert dispatch._ao_to_mo_route(large, 32, 224, 256) == "trn2"
        assert dispatch._ao_to_mo_route(torch.empty(npair, 512), 32, 224, 256) == "aten"
        small = torch.empty(128 * 129 // 2, 256, device="meta")
        assert dispatch._ao_to_mo_route(small, 16, 112, 128) == "aten"
        # ... a packed one only pads the gather indices, but padded nbasis
        # rows waste work: 160/129/256 (8.5e8) stays on aten, 300/129/700 runs.
        pk160 = torch.empty(160 * 161 // 2, 256, device="meta")
        assert dispatch._ao_to_mo_route(pk160, 129, 31, 160) == "aten"
        pk300 = torch.empty(300 * 301 // 2, 700, device="meta")
        assert dispatch._ao_to_mo_route(pk300, 129, 171, 300) == "trn2"
        monkeypatch.setattr(dispatch, "_backend", "nki")
        assert dispatch._ao_to_mo_route(small, 16, 112, 128) == "trn2"
        # The gather-index chunk counts against SBUF.
        full_b = dispatch._ao_to_mo_trn2_sbuf_bytes(1024, 32, 1000, 512, 4)
        pk_b = dispatch._ao_to_mo_trn2_sbuf_bytes(1024, 32, 1000, 512, 4, packed=True)
        assert pk_b - full_b == 4 * 8 * 1024

    @pytest.mark.parametrize("nocc", [1, 5, 128, 129, 160, 200, 256, 257, 384, 500])
    def test_ao_to_mo_occ_blocks_cover_nocc(self, nocc):
        from trntensor.nki._kernels import ao_to_mo_trn2_occ_blocks

        blocks = ao_to_mo_trn2_occ_blocks(nocc)
        assert len(blocks) == -(-nocc // 128)
        assert all(0 < sz <= 128 for _, sz in blocks)
        assert max(sz for _, sz in blocks) - min(sz for _, sz in blocks) <= 1
        assert [o for o, _ in blocks] == [
            sum(sz for _, sz in blocks[:b]) for b in range(len(blocks))
        ]
        assert sum(sz for _, sz in blocks) == nocc

    @pytest.mark.parametrize("n,g", [(1, 4), (4, 4), (5, 4), (129, 4), (257, 2), (7, 1)])
    def test_ao_to_mo_groups_cover_range(self, n, g):
        from trntensor.nki._kernels import ao_to_mo_trn2_groups

        runs = ao_to_mo_trn2_groups(n, g)
        assert [i for o, sz in runs for i in range(o, o + sz)] == list(range(n))
        assert all(sz == g for _, sz in runs[:-1]) and 0 < runs[-1][1] <= g

    @pytest.mark.parametrize("nbasis,nbp,naux,tp", [(256, 256, 768, 384), (200, 256, 512, 256)])
    def test_tril_gather_images_address_the_packed_rows(self, nbasis, nbp, naux, tp):
        from trntensor.nki._kernels import ao_to_mo_trn2_nub

        img = dispatch._tril_gather_images(nbasis, nbp, naux, tp).view(torch.int32).long()
        npc, nub = naux // tp, ao_to_mo_trn2_nub(tp)
        rows = dispatch._tril_rows(nbasis)
        for c in (0, npc - 1):
            for k in range(nbp // 128):
                for v0 in (0, nbp - nub):
                    got = img[c, :, k * nbp + v0 : k * nbp + v0 + nub].T.flatten()
                    got = got.reshape(128, nub)  # [p, u] after the row-major write
                    mu = torch.arange(k * 128, (k + 1) * 128)[:, None].expand(128, nub)
                    nu = torch.arange(v0, v0 + nub)[None, :].expand(128, nub)
                    ok = (mu < nbasis) & (nu < nbasis)
                    want = rows[mu.clamp(max=nbasis - 1), nu.clamp(max=nbasis - 1)] * npc + c
                    assert torch.equal(got[ok], want[ok])
                    assert torch.equal(got[~ok], torch.full_like(got[~ok], c))

    @pytest.mark.parametrize("nocc", [1, 2, 5, 6, 7])
    def test_mp2_row_walk_matches_reference(self, nocc):
        from trntensor.quantum import _cpu_mp2_energy

        g = torch.Generator().manual_seed(nocc)
        B = torch.randn(nocc, 20, 40, generator=g, dtype=torch.float64) * 0.1
        eo = -torch.rand(nocc, generator=g, dtype=torch.float64) - 1.0
        ev = torch.rand(20, generator=g, dtype=torch.float64) + 0.5
        dims = dispatch._mp2_row_dims(nocc, 20, 40)
        assert dims["nd_pad"] % 2 == 0
        torch.testing.assert_close(
            dispatch._mp2_row_reference(B, eo, ev).double(),
            _cpu_mp2_energy(B, eo, ev).double(),
            rtol=1e-6,
            atol=1e-9,
        )


class TestHostInputRouting:
    """#56: host operands under native "auto" upload, run on the device, come back."""

    @pytest.fixture(autouse=True)
    def _native(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_backend", "auto")
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "meta")
        monkeypatch.setattr(dispatch, "_MIN_NKI_FLOPS_NATIVE", 1000)
        monkeypatch.setattr(dispatch, "_MIN_NKI_FLOPS_NATIVE_PINNED", dispatch.NKI_NEVER)
        monkeypatch.setattr(dispatch, "_EINSUM_HOST_OFFLOAD_MACS", 1000)
        monkeypatch.setattr(dispatch, "_host_thread_scale", lambda: 1.0)
        for var in ("TRNTENSOR_FORCE_BACKEND", "TRNTENSOR_HOST_ROUTE", "TRNTENSOR_REQUIRE_NKI"):
            monkeypatch.delenv(var, raising=False)

    def test_offload_host_policy(self, monkeypatch):
        x = torch.empty(4)
        assert dispatch._offload_host(100, 100, x) is True
        assert dispatch._offload_host(99, 100, x) is False
        # Only host operands of an uploadable dtype.
        assert dispatch._offload_host(100, 100, x, torch.empty(4, device="meta")) is False
        assert dispatch._offload_host(100, 100, x.double()) is False
        assert dispatch._offload_host(100, 100, x.bfloat16()) is True
        # The env override replaces the size test, not the dtype test.
        monkeypatch.setenv("TRNTENSOR_HOST_ROUTE", "device")
        assert dispatch._offload_host(0, 100, x) is True
        assert dispatch._offload_host(0, 100, x.double()) is False
        monkeypatch.setenv("TRNTENSOR_HOST_ROUTE", "host")
        assert dispatch._offload_host(10**15, 100, x) is False
        monkeypatch.setenv("TRNTENSOR_HOST_ROUTE", "bogus")
        with pytest.raises(ValueError, match="TRNTENSOR_HOST_ROUTE"):
            dispatch._offload_host(100, 100, x)

    def test_thresholds_scale_with_host_threads(self, monkeypatch):
        x = torch.empty(4)
        monkeypatch.setattr(dispatch, "_host_thread_scale", lambda: 4.0)
        assert dispatch._offload_host(399, 100, x) is False
        assert dispatch._offload_host(400, 100, x) is True
        assert dispatch._offload_host(400, 100, x, floor=401) is False
        monkeypatch.undo()
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(8)
            assert dispatch._host_thread_scale() == 8 / dispatch._HOST_MODEL_THREADS
        finally:
            torch.set_num_threads(threads)

    def test_explicit_backends_keep_their_route(self, monkeypatch):
        x = torch.empty(4)
        monkeypatch.setenv("TRNTENSOR_HOST_ROUTE", "device")
        monkeypatch.setattr(dispatch, "_backend", "nki")
        assert dispatch._offload_host(100, 100, x) is False
        monkeypatch.setattr(dispatch, "_backend", "auto")
        monkeypatch.setattr(dispatch, "_use_nki", lambda: False)  # "pytorch"
        assert dispatch._offload_host(100, 100, x) is False
        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        assert dispatch._offload_host(100, 100, x) is False

    def test_matmul_route_env_override(self, monkeypatch):
        assert dispatch._route(999, pinned=False) == "host"
        monkeypatch.setenv("TRNTENSOR_HOST_ROUTE", "device")
        assert dispatch._route(1, pinned=False) == "aten"
        monkeypatch.setenv("TRNTENSOR_HOST_ROUTE", "host")
        assert dispatch._route(10**15, pinned=False) == "host"
        assert dispatch._route(10**15, pinned=True) == "host"  # aten on the device

    def test_float64_host_matmul_stays_on_host(self):
        A = torch.empty(64, 64, dtype=torch.float64)
        assert dispatch._route_for(10**12, A, A) == "host"
        assert dispatch._route_for(10**12, A.float(), A.float()) == "aten"

    def _fake_device(self, monkeypatch, value):
        from trntensor import quantum

        seen = []

        def on_device(fn, *ts):
            seen.append(tuple(t.shape for t in ts))
            return value

        monkeypatch.setattr(quantum, "_on_device", on_device)
        return seen

    def test_mp2_energy_host_input_offloads_above_threshold(self, monkeypatch):
        from trntensor.quantum import _cpu_mp2_energy

        monkeypatch.setattr(dispatch, "_MP2_HOST_OFFLOAD_MACS", 4 * 4 * 8 * 8 * 16)
        seen = self._fake_device(monkeypatch, torch.tensor(42.0))
        B = torch.randn(4, 8, 16) * 0.1
        eo, ev = -torch.rand(4) - 1.0, torch.rand(8) + 0.5
        assert float(trntensor.mp2_energy(B, eo, ev)) == 42.0
        assert seen == [((4, 8, 16), (4,), (8,))]
        small = B[:3].contiguous()
        e = trntensor.mp2_energy(small, eo[:3], ev)
        torch.testing.assert_close(e, _cpu_mp2_energy(small, eo[:3], ev))
        monkeypatch.setenv("TRNTENSOR_HOST_ROUTE", "host")
        torch.testing.assert_close(trntensor.mp2_energy(B, eo, ev), _cpu_mp2_energy(B, eo, ev))
        assert len(seen) == 1

    def test_mp2_energy_falls_back_to_host_when_device_fails(self, monkeypatch):
        from trntensor import quantum

        B = torch.randn(4, 8, 16) * 0.1
        eo, ev = -torch.rand(4) - 1.0, torch.rand(8) + 0.5

        def boom(*a):
            raise RuntimeError("NRT_RESOURCE")

        assert quantum._on_device(boom, B) is None
        monkeypatch.setenv("TRNTENSOR_REQUIRE_NKI", "1")
        with pytest.raises(RuntimeError, match="NRT_RESOURCE"):
            quantum._on_device(boom, B)
        monkeypatch.delenv("TRNTENSOR_REQUIRE_NKI")
        monkeypatch.setattr(dispatch, "_MP2_HOST_OFFLOAD_MACS", 0)
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "nosuchdev")  # the upload raises
        torch.testing.assert_close(
            trntensor.mp2_energy(B, eo, ev), quantum._cpu_mp2_energy(B, eo, ev)
        )

    @pytest.mark.parametrize("packed", [False, True])
    def test_ao_to_mo_host_input_offloads(self, monkeypatch, packed):
        from trntensor.quantum import _cpu_ao_to_mo_transform, pack_tril

        nb, naux, nocc, nvir = 8, 16, 2, 6
        eri = torch.randn(nb, nb, naux)
        eri = eri + eri.transpose(0, 1)
        C_occ, C_vir = torch.randn(nb, nocc), torch.randn(nb, nvir)
        arg = pack_tril(eri) if packed else eri
        for name in ("_AO_TO_MO_HOST_OFFLOAD_MACS", "_AO_TO_MO_HOST_OFFLOAD_MACS_PACKED"):
            monkeypatch.setattr(dispatch, name, nocc * nb * nb * naux)
        marker = torch.full((nocc, nvir, naux), 7.0)
        seen = self._fake_device(monkeypatch, marker)
        downloads = []
        monkeypatch.setattr(dispatch, "_to_host", lambda t, dev: downloads.append(dev) or t)
        assert torch.equal(trntensor.ao_to_mo_transform(arg, C_occ, C_vir), marker)
        assert seen == [((nb, nocc), (nb, nvir))] and downloads == ["cpu"]
        # Below the threshold: the host route, unchanged.
        for name in ("_AO_TO_MO_HOST_OFFLOAD_MACS", "_AO_TO_MO_HOST_OFFLOAD_MACS_PACKED"):
            monkeypatch.setattr(dispatch, name, nocc * nb * nb * naux + 1)
        torch.testing.assert_close(
            trntensor.ao_to_mo_transform(arg, C_occ, C_vir),
            _cpu_ao_to_mo_transform(eri, C_occ, C_vir),
        )
        assert len(seen) == 1

    def _capture_downloads(self, monkeypatch):
        got = []

        def to_host(t, dev):
            got.append(t.device.type)
            return torch.full(t.shape, 3.0)

        monkeypatch.setattr(dispatch, "_to_host", to_host)
        return got

    def test_einsum_torch_plan_offloads(self, monkeypatch):
        got = self._capture_downloads(monkeypatch)
        a, b = torch.randn(8, 4), torch.randn(8, 8, 16)
        monkeypatch.setattr(dispatch, "_EINSUM_HOST_MIN_INTENSITY", 1.0)
        out = trntensor.einsum("mi,mnP->inP", a, b)  # 4096 MACs, 6 KiB moved
        assert got == [] and torch.allclose(out, torch.einsum("mi,mnP->inP", a, b))
        monkeypatch.setattr(dispatch, "_EINSUM_HOST_MIN_INTENSITY", 0.1)
        out = trntensor.einsum("mi,mnP->inP", a, b)
        assert got == ["meta"] and out.shape == (4, 8, 16) and bool((out == 3.0).all())

    def test_einsum_path_plan_offloads_once(self, monkeypatch):
        got = self._capture_downloads(monkeypatch)
        monkeypatch.setattr(dispatch, "_EINSUM_HOST_MIN_INTENSITY", 0.0)
        a, b, c = torch.randn(8, 2), torch.randn(8, 6), torch.randn(8, 8, 16)
        out = trntensor.einsum("mi,na,mnP->iaP", a, b, c)
        assert got == ["meta"] and out.shape == (2, 6, 16)

    def test_einsum_low_reuse_stays_on_host(self, monkeypatch):
        got = self._capture_downloads(monkeypatch)
        x = torch.randn(64, 64)
        for sub, ops in (("ij,ij->ij", (x, x)), ("ab,cd->abcd", (x[:8, :8], x[:8, :8]))):
            torch.testing.assert_close(trntensor.einsum(sub, *ops), torch.einsum(sub, *ops))
        assert got == []
        # The env override forces it; fp64 and kahan never leave the host.
        monkeypatch.setenv("TRNTENSOR_HOST_ROUTE", "device")
        trntensor.einsum("ij,ij->ij", x, x)
        assert got == ["meta"]
        trntensor.einsum("ij,ij->ij", x.double(), x.double())
        trntensor.einsum("ij,ijk->k", x, torch.randn(64, 64, 2), precision="kahan")
        assert got == ["meta"]

    def test_path_macs_sums_binary_steps(self):
        from trntensor.plan import _greedy_path_search, _path_macs

        size = {"m": 8, "n": 8, "i": 2, "a": 6, "P": 16}
        terms = ["mi", "na", "mnP"]
        path = _greedy_path_search(terms, "iaP", size)
        # mi,mnP -> inP (8·2·8·16), then na,inP -> iaP (8·6·2·16).
        assert _path_macs(terms, "iaP", size, path) == 8 * 2 * 8 * 16 + 8 * 6 * 2 * 16


class TestResidency:
    def test_to_device_native_places_on_neuron(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_to_xla", _no_xla)
        moved = []

        class T:
            device = torch.device("cpu")

            def to(self, dev):
                moved.append(dev)
                return "on-" + dev

        assert trntensor.to_device(T()) == "on-neuron"
        assert trntensor.to_xla(T()) == "on-neuron"  # automatic placement
        assert moved == ["neuron", "neuron"]

    def test_to_device_xla_path_uses_to_xla_helper(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        sentinel = torch.ones(1)
        monkeypatch.setattr(dispatch, "_to_xla", lambda *ts: ([sentinel], ts[0].device))
        assert trntensor.to_device(torch.zeros(1)) is sentinel
        assert trntensor.to_xla(torch.zeros(1)) is sentinel

    def test_to_device_without_nki_raises(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", False)
        with pytest.raises(RuntimeError, match="NKI runtime"):
            trntensor.to_device(torch.zeros(1))

    def test_from_device_cpu_noop(self):
        t = torch.zeros(2)
        assert trntensor.from_device(t) is t
        assert trntensor.from_xla(t) is t


class TestXlaDeprecationHook:
    def _xla_selected(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_xla_torch_neuronx())
        _set_torch_xla_present(monkeypatch, True)

    def test_off_by_default(self, monkeypatch):
        self._xla_selected(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            assert dispatch._get_dispatch_path() == "xla"
            trntensor.from_xla(torch.zeros(1))
            trntensor.from_device(torch.zeros(1))

    def test_fires_once_when_enabled(self, monkeypatch):
        self._xla_selected(monkeypatch)
        monkeypatch.setenv("TRNSCI_XLA_DEPRECATION", "1")
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            dispatch._get_dispatch_path()
            dispatch._get_dispatch_path()
        dep = [w for w in rec if issubclass(w.category, DeprecationWarning)]
        assert len(dep) == 1
        assert str(dep[0].message) == (
            "the PyTorch/XLA path is deprecated on Trn2/Trn3; use TorchNeuron (native). "
            "Trn1/Inf2 remain supported in maintenance mode."
        )

    def test_not_on_native_path(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        monkeypatch.setenv("TRNSCI_XLA_DEPRECATION", "1")
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            assert dispatch._get_dispatch_path() == "native"

    def test_to_xla_from_xla_warn_once_when_enabled(self, monkeypatch):
        monkeypatch.setenv("TRNSCI_XLA_DEPRECATION", "1")
        monkeypatch.setattr(dispatch, "HAS_NKI", False)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            for _ in range(2):
                trntensor.from_xla(torch.zeros(1))
                with pytest.raises(RuntimeError):
                    trntensor.to_xla(torch.zeros(1))
        msgs = [str(w.message) for w in rec if issubclass(w.category, DeprecationWarning)]
        assert len(msgs) == 2
        assert any("trntensor.to_xla is deprecated; use trntensor.to_device" in m for m in msgs)
        assert any("trntensor.from_xla is deprecated; use trntensor.from_device" in m for m in msgs)

    def test_internal_residency_never_warns(self, native_host, monkeypatch):
        monkeypatch.setenv("TRNSCI_XLA_DEPRECATION", "1")
        _install_ops(monkeypatch, native_host, matmul=lambda a, b, use_sr=False: a @ b)
        A = torch.randn(64, 32)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            trntensor.multi_einsum(
                ("ij,jk->ik", A, torch.randn(32, 16)), ("ij,jk->ik", A, torch.randn(32, 8))
            )


class TestLazyRegistration:
    def test_import_does_not_register_ops(self):
        # Fresh interpreter: importing trntensor (and the dispatch, parallel and
        # collectives modules) must not load `_native` or import torch_neuronx /
        # torch_xla, and must not run path detection.
        code = (
            "import sys, trntensor, trntensor.nki.dispatch as d, trntensor.parallel, "
            "trntensor.nki.collectives; "
            "bad = [m for m in ('trntensor.nki._native', 'torch_neuronx', 'torch_xla') "
            "if m in sys.modules]; "
            "assert not bad, bad; assert d._dispatch_path is None"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_ops_registered_on_first_native_use(self, monkeypatch):
        recorded = {}
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(recorded=recorded)
        )
        assert "trntensor.nki._native" not in sys.modules
        assert recorded == {}

        ops = dispatch._get_native_ops()

        assert set(ops) == EXPECTED_OPS
        assert set(recorded) == {f"trntensor::{name}" for name in EXPECTED_OPS}
        assert all(mutates == {} for _, mutates, _ in recorded.values())
        assert all(fake is not None for _, _, fake in recorded.values())

        recorded.clear()
        assert dispatch._get_native_ops() is ops
        assert recorded == {}

    def test_op_signatures_build_a_schema(self, monkeypatch):
        recorded = {}
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(recorded=recorded)
        )
        dispatch._get_native_ops()
        assert len(recorded) == len(EXPECTED_OPS)
        schemas = {}
        for name, (fn, mutates, _) in recorded.items():
            schema = torch.library.infer_schema(fn, mutates_args=mutates)
            assert schema.endswith("-> Tensor"), (name, schema)
            assert "Tensor" in schema.split("->")[0], (name, schema)
            schemas[name] = schema
        assert "bool use_sr=False" in schemas["trntensor::matmul"]
        assert "bool use_sr=False" in schemas["trntensor::batched_matmul"]

    def test_wrappers_call_kernels_with_use_sr(self, monkeypatch):
        recorded = {}
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(recorded=recorded)
        )
        seen = []
        monkeypatch.setattr(
            _kernels,
            "matmul_kernel",
            lambda a, b, use_sr=False: seen.append(use_sr) or a @ b,
            raising=False,
        )
        ops = dispatch._get_native_ops()
        a = torch.ones(2, 2)
        torch.testing.assert_close(ops["matmul"](a, a, True), a @ a)
        assert seen == [True]

    def test_fake_fns_give_kernel_output_shapes(self, monkeypatch):
        recorded = {}
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(recorded=recorded)
        )
        dispatch._get_native_ops()

        def fake(name):
            return recorded[f"trntensor::{name}"][2]

        def m(*shape, dtype=torch.float32):
            return torch.empty(*shape, dtype=dtype, device="meta")

        out = fake("matmul")(m(256, 128, dtype=torch.bfloat16), m(128, 512, dtype=torch.bfloat16))
        assert out.shape == (256, 512) and out.dtype == torch.bfloat16
        assert fake("matmul")(m(128, 128), m(128, 64), True).shape == (128, 64)
        assert fake("batched_matmul")(m(3, 128, 256), m(3, 256, 512)).shape == (3, 128, 512)
        mp2 = fake("mp2_energy")(m(5, 128, 256), m(128, 5), m(256, 1), m(128, 256))
        assert mp2.shape == (5, 5) and mp2.dtype == torch.float32
        b = fake("ao_to_mo_transform")(m(256, 256, 4), m(256, 16), m(256, 512))
        assert b.shape == (16, 512, 4)
        bp = fake("ao_to_mo_trn2_packed")(
            m(32896 * 3, 256), m(3, 128, 512, dtype=torch.int32), m(256, 16), m(256, 512)
        )
        assert bp.shape == (16, 512, 768)
        xt = fake("df_half_packed")(
            m(32896 * 6, 201), m(2, 4, 128, 128, dtype=torch.int32), m(256, 42)
        )
        assert xt.shape == (402, 4, 42, 64)
        # 1206 = 512 + 512 + 182: rows (npair·1206 / 2, 2), a short last chunk.
        xs = fake("df_half_packed")(
            m(32896 * 603, 2), m(3, 4, 128, 128, dtype=torch.int32), m(256, 42), 8, 512, 182
        )
        assert xs.shape == (1206, 4, 42, 64)
        assert fake("df_exchange_syrk")(xt, m(2, 256, 256)).shape == (2, 256, 256)
        assert fake("df_coulomb_d")(m(31375, 1206), m(31375, 1)).shape == (2, 1, 1206)
        assert fake("df_coulomb_j")(m(31375, 1206), m(128, 1206)).shape == (128, 244)


class TestKernelRoutesTakeFp32:
    """Under explicit ``set_backend("nki")``, float64 operands reach the fp32
    chemistry kernels as float32 and the result comes back float64 (#87: inf
    on Trn2 through 0.22.0). Under ``TRNTENSOR_REQUIRE_NKI=1`` they raise
    instead (the fp64 policy, #92); ``tests/test_kernel_dtype_guard.py``
    covers that and ``"auto"``."""

    @pytest.fixture(autouse=True)
    def _explicit_nki(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_backend", "nki")
        monkeypatch.delenv("TRNTENSOR_REQUIRE_NKI", raising=False)
        monkeypatch.delenv("TRNTENSOR_FORCE_BACKEND", raising=False)
        monkeypatch.setattr(dispatch, "_REQUIRE_NKI", False)
        monkeypatch.setattr(dispatch, "_fp64_warned", set())
        self.calls = 0

    def _fp32_only(self, fn):
        def wrapped(*ts):
            for t in ts:
                assert t.dtype == torch.float32, t.dtype
            self.calls += 1
            return fn(*ts)

        return wrapped

    @pytest.mark.parametrize("packed", [False, True])
    def test_ao_to_mo_transform(self, monkeypatch, packed):
        import trntensor.quantum as q

        monkeypatch.setattr(q, "_ao_to_mo_route", lambda *a: "trn2")

        def ref(eri, co, cv):
            if eri.dim() == 2:
                eri = trntensor.unpack_tril(eri, co.shape[0])
            return torch.einsum("mi,na,mnP->iaP", co, cv, eri)

        name = "_nki_ao_to_mo_trn2_packed" if packed else "_nki_ao_to_mo_trn2"
        monkeypatch.setattr(dispatch, name, self._fp32_only(ref))
        g = torch.Generator().manual_seed(4)
        eri = torch.randn(6, 6, 5, generator=g, dtype=torch.float64)
        eri = eri + eri.transpose(0, 1)
        co = torch.randn(6, 2, generator=g, dtype=torch.float64)
        cv = torch.randn(6, 3, generator=g, dtype=torch.float64)
        inp = trntensor.pack_tril(eri) if packed else eri
        with pytest.warns(UserWarning, match="fp32 accuracy"):
            out = trntensor.ao_to_mo_transform(inp, co, cv)
        assert self.calls == 1  # the kernel ran (no silent aten fallback)
        assert out.dtype == torch.float64
        torch.testing.assert_close(
            out, torch.einsum("mi,na,mnP->iaP", co, cv, eri), atol=1e-4, rtol=1e-5
        )

    def test_df_exchange(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_df_exchange_route", lambda *a: "trn2")

        def k(B, co):
            full = trntensor.unpack_tril(B, co.shape[0])
            X = torch.einsum("mnP,mi->inP", full, co)
            return torch.einsum("inP,imP->nm", X, X)

        monkeypatch.setattr(dispatch, "_nki_df_exchange", self._fp32_only(k))
        g = torch.Generator().manual_seed(5)
        eri = torch.randn(5, 5, 4, generator=g, dtype=torch.float64)
        eri = eri + eri.transpose(0, 1)
        co = torch.randn(5, 2, generator=g, dtype=torch.float64)
        with pytest.warns(UserWarning, match="fp32 accuracy"):
            K = trntensor.df_exchange(trntensor.pack_tril(eri), co, alpha=2.0)
        assert self.calls == 1
        ref = 2.0 * torch.einsum("lmp,li,knp,ki->mn", eri, co, eri, co)
        assert K.dtype == torch.float64
        torch.testing.assert_close(K, ref, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("big", ["eri", "half"])
def test_ao_to_mo_aten_large_operand_avoids_transposed_lhs(monkeypatch, big):
    """Large device operands skip einsum's transposed-LHS matmul (#97, aws-neuron-sdk#1448)."""
    from trntensor import quantum

    nb, naux, nocc, nvir = 12, 20, 5, 7
    g = torch.Generator().manual_seed(0)
    eri = torch.randn(nb, nb, naux, generator=g)
    C_occ, C_vir = torch.randn(nb, nocc, generator=g), torch.randn(nb, nvir, generator=g)
    ref = torch.einsum(
        "na,inP->iaP", C_vir.double(), torch.einsum("mi,mnP->inP", C_occ.double(), eri.double())
    )
    calls = []
    real_einsum = torch.einsum
    monkeypatch.setattr(torch, "einsum", lambda *a, **k: calls.append(a[0]) or real_einsum(*a, **k))
    # Below the limit (or off the device): the einsum route, unchanged.
    out = quantum._cpu_ao_to_mo_transform(eri, C_occ, C_vir)
    assert calls == ["mi,mnP->inP", "na,inP->iaP"]
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-5)
    # CPU standing in for the device; the limit at the eri or the half-transformed size.
    monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
    limit = eri.numel() * 4 if big == "eri" else nocc * nb * naux * 4
    monkeypatch.setattr(dispatch, "_ATEN_TRANSPOSED_LHS_MAX_BYTES", limit)
    calls.clear()
    out = quantum._cpu_ao_to_mo_transform(eri, C_occ, C_vir)
    assert calls == []
    assert out.shape == (nocc, nvir, naux)
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-5)
    # The public entry point takes the same route (full and packed eri).
    eri_s = eri + eri.transpose(0, 1)
    ref_s = torch.einsum(
        "na,inP->iaP", C_vir.double(), torch.einsum("mi,mnP->inP", C_occ.double(), eri_s.double())
    )
    for arg in (eri_s, quantum.pack_tril(eri_s)):
        calls.clear()
        out = trntensor.ao_to_mo_transform(arg, C_occ, C_vir)
        assert "mi,mnP->inP" not in calls
        torch.testing.assert_close(out.double(), ref_s, rtol=1e-5, atol=1e-5)
