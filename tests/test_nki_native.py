"""
Native TorchNeuron dispatch on hardware (Trn2/Trn3, torch-neuronx 2.14+).

Skipped unless the dispatch path resolves to "native": these do not run on
the XLA lineage (Trn1) or off-hardware. The existing kernel-correctness
suite (test_nki_kernels.py) also exercises the native path automatically on
a TorchNeuron host; this file covers what is specific to it — custom-op
registration, no torch_xla, direct op calls, torch.compile, and residency
on the ``neuron`` device.
"""

import subprocess
import sys

import pytest
import torch

from trntensor.nki import HAS_NKI
from trntensor.nki.dispatch import _get_dispatch_path, _use_simulator


def _native() -> bool:
    if not HAS_NKI or _use_simulator():
        return False
    try:
        return _get_dispatch_path() == "native"
    except Exception:
        return False


pytestmark = [
    pytest.mark.neuron,
    pytest.mark.skipif(not _native(), reason="requires TorchNeuron (native) dispatch path"),
]

ATOL = 1e-3
RTOL = 1e-4


def _ops():
    from trntensor.nki.dispatch import _get_native_ops

    return _get_native_ops()


def _dev(*ts):
    return [t.to("neuron") for t in ts]


@pytest.fixture
def nki_backend(monkeypatch):
    import trntensor
    from trntensor.nki import dispatch

    for name in ("_MIN_NKI_FLOPS_NATIVE", "_MIN_NKI_FLOPS_NATIVE_PINNED"):
        monkeypatch.setattr(dispatch, name, 0)
    prev = trntensor.get_backend()
    trntensor.set_backend("nki")
    yield
    trntensor.set_backend(prev)


class TestNativeDispatch:
    def test_native_path_never_imports_torch_xla(self):
        """Path selection and op registration in a fresh interpreter never
        import torch_xla.

        The subprocess deliberately stops before any kernel launch: inside
        the suite the parent pytest already holds the visible NeuronCore, so
        a launch in a child process fails in ``nrt_init`` (NRT_FAILURE).
        The launch half of the check runs in-process in
        ``test_launch_does_not_import_torch_xla``.
        """
        code = (
            "import sys, torch, trntensor; "
            "from trntensor.nki import dispatch as d; "
            "assert d._dispatch_path is None; "
            "d._dispatch_path = 'native'; "  # skip the device probe: no runtime init
            "d._get_native_ops(); "
            "assert 'trntensor.nki._native' in sys.modules; "
            "assert hasattr(torch.ops.trntensor, 'matmul'); "
            "assert 'torch_xla' not in sys.modules, 'torch_xla imported'"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_launch_does_not_import_torch_xla(self, nki_backend):
        import trntensor

        if "torch_xla" in sys.modules:
            pytest.skip("torch_xla was imported by another test in this process")
        a, b = torch.randn(128, 128), torch.randn(128, 256)
        out = trntensor.einsum("ij,jk->ik", a, b)
        torch.testing.assert_close(out, a @ b, atol=ATOL, rtol=RTOL)
        assert "trntensor.nki._native" in sys.modules, "kernel did not launch"
        assert "torch_xla" not in sys.modules

    def test_ops_registered_in_torch_ops(self):
        _ops()
        for name in (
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
        ):
            assert hasattr(torch.ops.trntensor, name)

    def test_matmul_op_eager_matches_reference(self):
        torch.manual_seed(0)
        a, b = torch.randn(256, 128), torch.randn(128, 512)
        out = torch.ops.trntensor.matmul(*_dev(a, b))
        assert out.device.type == "neuron"
        torch.testing.assert_close(out.cpu(), a @ b, atol=ATOL, rtol=RTOL)

    def test_matmul_op_use_sr_compiles_and_matches(self):
        torch.manual_seed(0)
        a, b = torch.randn(128, 128), torch.randn(128, 512)
        out = torch.ops.trntensor.matmul(*_dev(a, b), use_sr=True)
        torch.testing.assert_close(out.cpu(), a @ b, atol=ATOL, rtol=RTOL)

    def test_batched_matmul_op_matches_reference(self):
        torch.manual_seed(1)
        a, b = torch.randn(3, 128, 128), torch.randn(3, 128, 256)
        out = torch.ops.trntensor.batched_matmul(*_dev(a, b)).cpu()
        torch.testing.assert_close(out, torch.bmm(a, b), atol=ATOL, rtol=RTOL)

    def test_matmul_op_inside_torch_compile(self):
        matmul = _ops()["matmul"]

        @torch.compile(backend="neuron", fullgraph=True)
        def scaled(a, b):
            return matmul(a, b) * 2.0

        torch.manual_seed(2)
        a, b = torch.randn(128, 128), torch.randn(128, 256)
        out = scaled(*_dev(a, b)).cpu()
        torch.testing.assert_close(out, (a @ b) * 2.0, atol=2 * ATOL, rtol=RTOL)

    def test_einsum_matches_reference(self, nki_backend):
        import trntensor

        torch.manual_seed(3)
        a, b = torch.randn(200, 130), torch.randn(130, 70)  # exercises padding
        out = trntensor.einsum("ij,jk->ik", a, b)
        assert out.device.type == "cpu"
        torch.testing.assert_close(out, a @ b, atol=ATOL, rtol=RTOL)

    def test_residency_on_neuron_device(self, nki_backend):
        import trntensor

        torch.manual_seed(4)
        a = trntensor.to_device(torch.randn(128, 128))
        b = trntensor.to_device(torch.randn(128, 256))
        assert a.device.type == "neuron"
        out = trntensor.einsum("ij,jk->ik", a, b)
        assert out.device.type == "neuron"
        ref = trntensor.from_device(a) @ trntensor.from_device(b)
        torch.testing.assert_close(trntensor.from_device(out), ref, atol=ATOL, rtol=RTOL)

    def test_df_mp2_pipeline_on_device(self, nki_backend):
        """ao_to_mo_transform -> mp2_energy with every operand resident on
        ``neuron``; the intermediate B never leaves the device."""
        import trntensor
        from trntensor.quantum import _cpu_mp2_energy

        torch.manual_seed(7)
        nbasis, nocc, nvir, naux = 32, 5, 10, 16
        eri = torch.randn(nbasis, nbasis, naux) * 0.1
        C_occ = torch.randn(nbasis, nocc)
        C_vir = torch.randn(nbasis, nvir)
        eps_occ = -torch.sort(torch.rand(nocc))[0] - 0.5
        eps_vir = torch.sort(torch.rand(nvir))[0] + 0.1

        dev = [trntensor.to_device(t) for t in (eri, C_occ, C_vir, eps_occ, eps_vir)]
        B_x = trntensor.ao_to_mo_transform(*dev[:3])
        assert B_x.device.type == "neuron"
        E = trntensor.from_device(trntensor.mp2_energy(B_x, *dev[3:]))

        B_ref = torch.einsum("mi,na,mnP->iaP", C_occ, C_vir, eri)
        torch.testing.assert_close(
            E, _cpu_mp2_energy(B_ref, eps_occ, eps_vir), atol=1e-3, rtol=1e-4
        )


class TestEagerHandle:
    """Eager calls take the cached handle; results match the custom op bit for bit."""

    @pytest.fixture
    def D(self, monkeypatch):
        from trntensor.nki import dispatch

        monkeypatch.setattr(dispatch, "_eager_handles", {})
        return dispatch

    @pytest.mark.parametrize("use_sr", [False, True])
    def test_matmul_handle_matches_op_and_is_cached(self, D, use_sr):
        from trntensor.nki import _kernels

        torch.manual_seed(0)
        a, b = _dev(torch.randn(256, 128), torch.randn(128, 512))
        op = _ops()["matmul"](a, b, use_sr=use_sr).cpu()
        for _ in range(3):
            out = D._native_call("matmul", [a, b], {"use_sr": use_sr})
            assert out.device.type == "neuron"
            assert torch.equal(out.cpu(), op)
        assert list(D._eager_handles) == [id(_kernels.matmul_kernel)]

    def _flag_on_off(self, D, monkeypatch, fn):
        monkeypatch.setattr(D, "_EAGER_HANDLE_ENABLED", False)
        ref = fn().cpu()
        assert D._eager_handles == {}
        monkeypatch.setattr(D, "_EAGER_HANDLE_ENABLED", True)
        out = fn().cpu()
        return out, ref

    def test_df_exchange_consts_pass_through(self, D, monkeypatch):
        """`df_half_packed` takes nub/tp/tail and `df_exchange_syrk` banks by keyword."""
        import trntensor
        from trntensor.nki import _kernels

        monkeypatch.setenv("TRNTENSOR_DF_K_TP", "256")
        g = torch.Generator().manual_seed(7)
        eri = torch.randn(300, 300, 600, generator=g, dtype=torch.float64) * 0.1
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C = torch.randn(300, 33, generator=g, dtype=torch.float64) / 300**0.5
        pk, c = trntensor.pack_tril(eri).float().to("neuron"), C.float().to("neuron")
        out, ref = self._flag_on_off(D, monkeypatch, lambda: D._nki_df_exchange(pk, c))
        assert torch.equal(out, ref)
        assert {id(_kernels.df_half_packed_kernel), id(_kernels.df_exchange_syrk_kernel)} <= set(
            D._eager_handles
        )

    def test_mp2_rows_direct_op_site_uses_handle(self, D, monkeypatch):
        from trntensor.nki import _kernels
        from trntensor.quantum import _cpu_mp2_energy

        g = torch.Generator().manual_seed(5)
        B = torch.randn(5, 128, 256, generator=g) * 0.05
        eo = -torch.rand(5, generator=g) - 1.0
        ev = torch.rand(128, generator=g) + 0.5
        args = _dev(B, eo, ev)
        out, ref = self._flag_on_off(D, monkeypatch, lambda: D._nki_mp2_energy_rows(*args))
        assert torch.equal(out, ref)
        assert id(_kernels.mp2_energy_row_kernel) in D._eager_handles
        e = float(_cpu_mp2_energy(B.double(), eo.double(), ev.double()))
        assert abs(float(out) - e) <= 1e-5 * abs(e)

    def test_flag_off_uses_op(self, D, monkeypatch):
        monkeypatch.setattr(D, "_EAGER_HANDLE_ENABLED", False)
        torch.manual_seed(1)
        a, b = torch.randn(128, 128), torch.randn(128, 256)
        out = D._native_call("matmul", _dev(a, b)).cpu()
        assert D._eager_handles == {}
        torch.testing.assert_close(out, a @ b, atol=ATOL, rtol=RTOL)

    def test_native_call_inside_compile_uses_op(self, D):
        @torch.compile(backend="neuron", fullgraph=True)
        def f(a, b):
            return D._native_call("matmul", [a, b], {"use_sr": False}) * 2.0

        torch.manual_seed(2)
        a, b = torch.randn(128, 128), torch.randn(128, 256)
        out = f(*_dev(a, b)).cpu()
        assert D._eager_handles == {}
        torch.testing.assert_close(out, (a @ b) * 2.0, atol=2 * ATOL, rtol=RTOL)


class TestNativeTrn2Kernels:
    """#51: the Trn2 AO→MO and MP2 row kernels on hardware (LNC=1 and LNC=2)."""

    @pytest.mark.parametrize(
        "nbasis,nocc,nvir,naux",
        [
            (128, 8, 120, 128),
            (256, 32, 200, 512),
            # nocc > 128: occupied blocks in stage 1, ragged stage-2 groups (#80).
            (256, 129, 127, 512),
            (300, 200, 100, 700),
            (384, 257, 127, 256),
        ],
    )
    def test_ao_to_mo_trn2_matches_reference(self, nbasis, nocc, nvir, naux):
        from trntensor.nki import dispatch

        g = torch.Generator().manual_seed(nbasis)
        eri = torch.randn(nbasis, nbasis, naux, generator=g) * 0.1
        C_occ = torch.randn(nbasis, nocc, generator=g)
        C_vir = torch.randn(nbasis, nvir, generator=g)
        out = dispatch._nki_ao_to_mo_trn2(*_dev(eri, C_occ, C_vir))
        assert out.device.type == "neuron" and out.shape == (nocc, nvir, naux)
        ref = torch.einsum("na,inP->iaP", C_vir, torch.einsum("mi,mnP->inP", C_occ, eri))
        torch.testing.assert_close(out.cpu(), ref, atol=1e-3, rtol=1e-4)

    @pytest.mark.parametrize(
        "nbasis,nocc,nvir,naux",
        [
            (128, 8, 120, 128),
            (200, 20, 180, 300),
            (256, 32, 224, 768),
            (256, 32, 200, 512),
            (256, 129, 127, 512),
            (300, 200, 100, 700),
        ],
    )
    def test_ao_to_mo_trn2_packed_matches_full_kernel(self, nbasis, nocc, nvir, naux):
        """#54: the packed kernel gathers the same blocks the full kernel loads,
        so the two agree bit for bit (padding included)."""
        import trntensor
        from trntensor.nki import dispatch

        g = torch.Generator().manual_seed(nbasis + naux)
        eri = torch.randn(nbasis, nbasis, naux, generator=g) * 0.1
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C_occ = torch.randn(nbasis, nocc, generator=g)
        C_vir = torch.randn(nbasis, nvir, generator=g)
        co, cv = _dev(C_occ, C_vir)
        out = dispatch._nki_ao_to_mo_trn2_packed(trntensor.pack_tril(eri).to("neuron"), co, cv)
        assert out.device.type == "neuron" and out.shape == (nocc, nvir, naux)
        full = dispatch._nki_ao_to_mo_trn2(eri.to("neuron"), co, cv)
        assert torch.equal(out.cpu(), full.cpu())
        ref = torch.einsum("na,inP->iaP", C_vir, torch.einsum("mi,mnP->inP", C_occ, eri))
        torch.testing.assert_close(out.cpu(), ref, atol=1e-3, rtol=1e-4)

    @pytest.mark.parametrize(
        "nbasis,nocc,nvir,naux",
        [
            (128, 8, 120, 128),
            (200, 20, 180, 300),
            (300, 200, 100, 87),  # odd chunk count: the programs split nocc
            (256, 129, 127, 768),  # two 384-wide chunks
            (1100, 40, 300, 96),  # 9 μ tiles: blocks of 8 + 1
            (256, 600, 100, 128),  # five occupied blocks: two passes
            (130, 7, 60, 1031),  # no divisor in [64, 512]: naux padded
        ],
    )
    def test_ao_to_mo_trn2_packed_blocked_matches_reference(
        self, monkeypatch, nbasis, nocc, nvir, naux
    ):
        """#112: the blocked packed kernel against an fp64 reference, and bit for
        bit against the resident kernel (same per-element PSUM chains)."""
        import trntensor
        from trntensor.nki import dispatch

        g = torch.Generator().manual_seed(nbasis + naux)
        eri = torch.randn(nbasis, nbasis, naux, generator=g) * 0.1
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C_occ = torch.randn(nbasis, nocc, generator=g)
        C_vir = torch.randn(nbasis, nvir, generator=g)
        co, cv = _dev(C_occ, C_vir)
        pk = trntensor.pack_tril(eri).to("neuron")
        monkeypatch.setenv("TRNTENSOR_AO_TO_MO_PACKED", "blocked")
        out = dispatch._nki_ao_to_mo_trn2_packed(pk, co, cv)
        assert out.device.type == "neuron" and out.shape == (nocc, nvir, naux)
        ref = torch.einsum(
            "na,inP->iaP", C_vir.double(), torch.einsum("mi,mnP->inP", C_occ.double(), eri.double())
        )
        err = (out.cpu().double() - ref).abs().max() / ref.abs().max()
        assert err < 1e-5, err
        if naux % 128 == 0:
            monkeypatch.setenv("TRNTENSOR_AO_TO_MO_PACKED", "resident")
            res = dispatch._nki_ao_to_mo_trn2_packed(pk, co, cv)
            assert torch.equal(out.cpu(), res.cpu())

    @pytest.mark.parametrize(
        "nbasis,nocc,naux,group,tp",
        [
            (128, 8, 128, 0, 0),
            (200, 21, 558, 0, 0),
            (256, 41, 1206, 0, 0),
            (300, 33, 600, 1, 0),
            (256, 41, 1206, 0, 512),  # 512 + 512 + 182, one launch
            (300, 33, 600, 1, 256),  # 256 + (256 + 88): the tail joins
            (200, 21, 1100, 2, 256),  # (256 + 256) + (256 + 256 + 76)
            (128, 600, 128, 0, 0),  # #157: 2 column groups of 300
            (200, 1025, 600, 1, 0),  # 3 column groups of 342 per aux group, 2 aux groups
        ],
    )
    def test_df_exchange_kernels_match_reference(self, monkeypatch, nbasis, nocc, naux, group, tp):
        """#60: gather + half transform + PSUM SYRK against the fp64 K,
        including odd nocc (padded), non-128 nbasis, partial aux tiles,
        several launch groups and 128-multiple chunks with a short last one;
        over 512 orbitals, column groups chained into the same partials (#157)."""
        import trntensor
        from trntensor.nki import dispatch

        if tp:
            monkeypatch.setenv("TRNTENSOR_DF_K_TP", str(tp))
        if group:
            monkeypatch.setattr(dispatch, "df_group_chunks", lambda *a: group)
        g = torch.Generator().manual_seed(nbasis + naux)
        eri = torch.randn(nbasis, nbasis, naux, generator=g, dtype=torch.float64) * 0.1
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C = torch.randn(nbasis, nocc, generator=g, dtype=torch.float64) / nbasis**0.5
        pk = trntensor.pack_tril(eri)
        out = dispatch._nki_df_exchange(pk.float().to("neuron"), C.float().to("neuron"))
        assert out.device.type == "neuron" and out.shape == (nbasis, nbasis)
        X = torch.einsum("li,lnP->inP", C, eri)
        ref = torch.einsum("imP,inP->mn", X, X)
        K = out.cpu().double()
        assert torch.equal(K, K.T)
        assert float((K - ref).abs().max() / ref.abs().max()) < 2e-6

    def test_df_exchange_aten_blocked_on_device(self, monkeypatch):
        """#157: the aten route on device-resident packed B, blocked over aux
        columns (9 blocks of 62 here, one shape): K matches the host fp64 K,
        stays on the device, and repeated calls give the same bits."""
        import trntensor
        import trntensor.quantum as q

        monkeypatch.setenv("TRNTENSOR_DF_EXCHANGE", "aten")
        nbasis, nocc, naux = 200, 200, 558
        monkeypatch.setattr(q, "_DF_K_GATHER_BYTES", nbasis * nbasis * 4 * 64)
        assert q._df_k_blocks(nbasis, nocc, naux, 4)[0] == 62
        g = torch.Generator().manual_seed(157)
        eri = torch.randn(nbasis, nbasis, naux, generator=g, dtype=torch.float64) * 0.1
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C = torch.randn(nbasis, nocc, generator=g, dtype=torch.float64) / nbasis**0.5
        B = trntensor.pack_tril(eri).float().to("neuron")
        Cd = C.float().to("neuron")
        K1 = trntensor.df_exchange(B, Cd, alpha=2.0)
        K2 = trntensor.df_exchange(B, Cd, alpha=2.0)
        assert K1.device.type == "neuron" and K1.shape == (nbasis, nbasis)
        assert torch.equal(K1.cpu(), K2.cpu())
        X = torch.einsum("li,lnP->inP", C, eri)
        ref = 2.0 * torch.einsum("imP,inP->mn", X, X)
        assert float((K1.cpu().double() - ref).abs().max() / ref.abs().max()) < 1e-5

    def test_df_exchange_auto_column_groups_on_device(self, monkeypatch):
        """#158: under "auto", device-resident packed B with more than 512
        orbitals takes the kernels in column groups (600 → 2 × 300). K matches
        the host fp64 K, repeated calls give the same bits, and the
        TRNTENSOR_DF_EXCHANGE=aten opt-out agrees."""
        import trntensor
        from trntensor.nki import dispatch

        prev = trntensor.get_backend()
        trntensor.set_backend("auto")
        try:
            nbasis, nocc, naux = 128, 600, 256
            g = torch.Generator().manual_seed(158)
            eri = torch.randn(nbasis, nbasis, naux, generator=g, dtype=torch.float64) * 0.1
            eri = 0.5 * (eri + eri.transpose(0, 1))
            C = torch.randn(nbasis, nocc, generator=g, dtype=torch.float64) / nbasis**0.5
            B = trntensor.pack_tril(eri).float().to("neuron")
            Cd = C.float().to("neuron")
            assert dispatch._df_exchange_route(B, nocc, nbasis) == "trn2"
            K1 = trntensor.df_exchange(B, Cd, alpha=2.0)
            K2 = trntensor.df_exchange(B, Cd, alpha=2.0)
            monkeypatch.setenv("TRNTENSOR_DF_EXCHANGE", "aten")
            Ka = trntensor.df_exchange(B, Cd, alpha=2.0)
        finally:
            trntensor.set_backend(prev)
        assert K1.device.type == "neuron" and K1.shape == (nbasis, nbasis)
        K = K1.cpu().double()
        assert torch.equal(K1.cpu(), K2.cpu())
        assert torch.equal(K, K.T)
        X = torch.einsum("li,lnP->inP", C, eri)
        ref = 2.0 * torch.einsum("imP,inP->mn", X, X)
        assert float((K - ref).abs().max() / ref.abs().max()) < 1e-5
        assert float((Ka.cpu().double() - ref).abs().max() / ref.abs().max()) < 1e-5

    @pytest.mark.parametrize("nbasis,naux", [(64, 300), (250, 1206)])
    def test_df_coulomb_kernels_match_reference(self, nbasis, naux):
        import trntensor
        from trntensor.nki import dispatch

        g = torch.Generator().manual_seed(nbasis)
        eri = torch.randn(nbasis, nbasis, naux, generator=g, dtype=torch.float64) * 0.1
        eri = 0.5 * (eri + eri.transpose(0, 1))
        D = torch.randn(nbasis, nbasis, generator=g, dtype=torch.float64)
        D = D + D.T
        pk = trntensor.pack_tril(eri)
        r = torch.tril_indices(nbasis, nbasis)
        pw = D[r[0], r[1]] * torch.where(r[0] == r[1], 1.0, 2.0).double()
        jp = dispatch._nki_df_coulomb(pk.float().to("neuron"), pw.float().to("neuron"))
        ref = pk @ (pk.T @ pw)
        assert float((jp.cpu().double() - ref).abs().max() / ref.abs().max()) < 2e-6

    def test_df_exchange_and_coulomb_auto_on_device(self):
        """Under "auto", device-resident packed B above the thresholds runs
        the kernels and the results stay on the device."""
        import trntensor

        prev = trntensor.get_backend()
        trntensor.set_backend("auto")
        try:
            g = torch.Generator().manual_seed(11)
            eri = torch.randn(200, 200, 558, generator=g) * 0.1
            eri = 0.5 * (eri + eri.transpose(0, 1))
            C = torch.randn(200, 21, generator=g) / 200**0.5
            B = trntensor.pack_tril(eri).to("neuron")
            K = trntensor.df_exchange(B, C.to("neuron"), alpha=2.0)
            J = trntensor.df_coulomb(B, (2 * C @ C.T).to("neuron"))
        finally:
            trntensor.set_backend(prev)
        assert K.device.type == "neuron" and J.device.type == "neuron"
        Kr = trntensor.df_exchange(trntensor.pack_tril(eri), C, alpha=2.0)
        Jr = trntensor.df_coulomb(trntensor.pack_tril(eri), 2 * C @ C.T)
        torch.testing.assert_close(K.cpu(), Kr, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(J.cpu(), Jr, atol=1e-3, rtol=1e-4)

    def test_packed_host_cderi_uploads_and_routes_to_packed_kernel(self, monkeypatch):
        """PySCF-layout (naux, npair) host integrals with device orbitals:
        uploaded as is, transposed on the device, packed kernel under auto."""
        import trntensor
        from trntensor.nki import dispatch

        calls = []
        ops = dict(_ops())
        fn = ops["ao_to_mo_trn2_packed"]
        ops["ao_to_mo_trn2_packed"] = lambda *a, **k: calls.append(1) or fn(*a, **k)
        monkeypatch.setattr(dispatch, "_native_ops", ops)
        # The spies count custom-op calls: keep launches off the eager handle.
        monkeypatch.setattr(dispatch, "_EAGER_HANDLE_ENABLED", False)
        prev = trntensor.get_backend()
        trntensor.set_backend("auto")
        try:
            g = torch.Generator().manual_seed(7)
            eri = torch.randn(256, 256, 512, generator=g) * 0.1
            eri = 0.5 * (eri + eri.transpose(0, 1))
            C_occ, C_vir = torch.randn(256, 32, generator=g), torch.randn(256, 224, generator=g)
            cderi = trntensor.pack_tril(eri).T.contiguous()  # (naux, npair)
            out = trntensor.ao_to_mo_transform(cderi, *_dev(C_occ, C_vir))
        finally:
            trntensor.set_backend(prev)
        assert calls == [1] and out.device.type == "neuron"
        ref = torch.einsum("na,inP->iaP", C_vir, torch.einsum("mi,mnP->inP", C_occ, eri))
        torch.testing.assert_close(out.cpu(), ref, atol=1e-3, rtol=1e-4)

    @pytest.mark.parametrize("nocc,nvir,naux", [(1, 64, 100), (5, 128, 256), (8, 200, 300)])
    def test_mp2_row_kernel_matches_reference(self, nocc, nvir, naux):
        from trntensor.nki import dispatch
        from trntensor.quantum import _cpu_mp2_energy

        g = torch.Generator().manual_seed(nocc)
        B = torch.randn(nocc, nvir, naux, generator=g) * 0.05
        eo = -torch.rand(nocc, generator=g) - 1.0
        ev = torch.rand(nvir, generator=g) + 0.5
        e = dispatch._nki_mp2_energy_rows(*_dev(B, eo, ev))
        ref = _cpu_mp2_energy(B.double(), eo.double(), ev.double())
        assert abs(float(e.cpu()) - float(ref)) <= 1e-5 * abs(float(ref))

    def test_auto_routes_large_problems_to_trn2_kernels(self, monkeypatch):
        import trntensor
        from trntensor.nki import dispatch

        calls = []
        ops = dict(_ops())
        for name in ("mp2_energy_row", "ao_to_mo_trn2"):
            fn = ops[name]
            ops[name] = lambda *a, _fn=fn, _n=name, **k: calls.append(_n) or _fn(*a, **k)
        monkeypatch.setattr(dispatch, "_native_ops", ops)
        # The spies count custom-op calls: keep launches off the eager handle.
        monkeypatch.setattr(dispatch, "_EAGER_HANDLE_ENABLED", False)
        prev = trntensor.get_backend()
        trntensor.set_backend("auto")
        try:
            B = torch.randn(32, 320, 1024) * 0.05
            eo, ev = -torch.rand(32) - 1.0, torch.rand(320) + 0.5
            trntensor.mp2_energy(*_dev(B, eo, ev))
            eri = torch.randn(256, 256, 512) * 0.1
            trntensor.ao_to_mo_transform(*_dev(eri, torch.randn(256, 32), torch.randn(256, 200)))
            # Small MP2 stays on aten.
            trntensor.mp2_energy(*_dev(B[:4, :32, :64].contiguous(), eo[:4], ev[:32]))
        finally:
            trntensor.set_backend(prev)
        assert calls.count("mp2_energy_row") == 32
        assert calls.count("ao_to_mo_trn2") == 1


class TestHostInputRouting:
    """#56: host inputs under "auto" upload, run on the device, and return on
    the host with the host route's result."""

    @pytest.fixture(autouse=True)
    def _auto(self, monkeypatch):
        import trntensor

        for var in ("TRNTENSOR_HOST_ROUTE", "TRNTENSOR_FORCE_BACKEND"):
            monkeypatch.delenv(var, raising=False)
        prev = trntensor.get_backend()
        trntensor.set_backend("auto")
        yield
        trntensor.set_backend(prev)

    def _uploads(self, monkeypatch):
        from trntensor.nki import dispatch

        seen = []
        real = dispatch._to_host

        def to_host(t, dev):
            seen.append(t.device.type)
            return real(t, dev)

        monkeypatch.setattr(dispatch, "_to_host", to_host)
        return seen

    def _both_routes(self, monkeypatch, fn):
        monkeypatch.setenv("TRNTENSOR_HOST_ROUTE", "host")
        ref = fn()
        monkeypatch.setenv("TRNTENSOR_HOST_ROUTE", "auto")
        return ref, fn()

    def test_mp2_energy(self, monkeypatch):
        import trntensor

        g = torch.Generator().manual_seed(0)
        B = torch.randn(16, 112, 384, generator=g) * 0.05
        eo, ev = -1.0 - torch.rand(16, generator=g), 0.5 + torch.rand(112, generator=g)
        ref, e = self._both_routes(monkeypatch, lambda: trntensor.mp2_energy(B, eo, ev))
        assert e.device.type == "cpu"
        torch.testing.assert_close(e, ref, rtol=1e-5, atol=0)

    @pytest.mark.parametrize("layout", ["full", "packed", "cderi"])
    def test_ao_to_mo_transform(self, monkeypatch, layout):
        import trntensor

        nb, naux, nocc = 128, 384, 16
        g = torch.Generator().manual_seed(1)
        eri = torch.randn(nb, nb, naux, generator=g)
        eri = (eri + eri.transpose(0, 1)).contiguous()
        arg = {
            "full": eri,
            "packed": trntensor.pack_tril(eri).contiguous(),
            "cderi": trntensor.pack_tril(eri).t().contiguous(),
        }[layout]
        if layout == "full":
            monkeypatch.setenv("TRNTENSOR_HOST_ROUTE", "device")  # below its threshold
        C_occ, C_vir = torch.randn(nb, nocc, generator=g), torch.randn(nb, nb - nocc, generator=g)
        ref = trntensor.quantum._cpu_ao_to_mo_transform(eri, C_occ, C_vir)
        seen = self._uploads(monkeypatch)
        out = trntensor.ao_to_mo_transform(arg, C_occ, C_vir)
        assert out.device.type == "cpu" and "neuron" in seen
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-3)

    def test_einsum_generic_and_path(self, monkeypatch):
        import trntensor

        g = torch.Generator().manual_seed(2)
        B = torch.randn(16, 112, 384, generator=g)
        C, X = torch.randn(256, 32, generator=g), torch.randn(256, 224, generator=g)
        eri = torch.randn(256, 256, 768, generator=g)
        seen = self._uploads(monkeypatch)
        for sub, ops in (("iap,jbp->ijab", (B, B)), ("mi,na,mnP->iaP", (C, X, eri))):
            seen.clear()
            out = trntensor.einsum(sub, *ops)
            assert out.device.type == "cpu" and seen == ["neuron"], (sub, seen)
            torch.testing.assert_close(out, torch.einsum(sub, *ops), rtol=1e-4, atol=1e-3)

    def test_float64_stays_on_host(self, monkeypatch):
        import trntensor

        A = torch.randn(1024, 1024, dtype=torch.float64)
        seen = self._uploads(monkeypatch)
        out = trntensor.einsum("ij,jk->ik", A, A)
        assert out.dtype == torch.float64 and seen == []
        torch.testing.assert_close(out, A @ A)
