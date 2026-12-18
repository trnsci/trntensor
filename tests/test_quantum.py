"""CPU-side tests for the quantum-chemistry primitives."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import trntensor
from trntensor.quantum import _cpu_mp2_energy


class TestMp2EnergyReference:
    def test_matches_manual_small(self):
        """4-index DF-MP2 on a hand-sized case; compare against a
        fully unrolled reference.
        """
        torch.manual_seed(0)
        nocc, nvir, naux = 2, 3, 5
        B = torch.randn(nocc, nvir, naux) * 0.1
        eps_occ = torch.tensor([-0.5, -0.4])
        eps_vir = torch.tensor([0.1, 0.2, 0.3])

        # Unrolled reference: explicitly build T_{ijab} and sum.
        T = torch.einsum("iap,jbp->ijab", B, B)
        denom = (
            eps_occ.view(-1, 1, 1, 1)
            + eps_occ.view(1, -1, 1, 1)
            - eps_vir.view(1, 1, -1, 1)
            - eps_vir.view(1, 1, 1, -1)
        )
        term = T * (2 * T - T.transpose(-1, -2)) / denom
        expected = term.sum()

        got = _cpu_mp2_energy(B, eps_occ, eps_vir)
        torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)

    def test_chunked_matches_unchunked(self, monkeypatch):
        """Chunking over i (bounded T memory) gives the same energy."""
        import trntensor.quantum as q

        torch.manual_seed(3)
        B = torch.randn(5, 6, 7, dtype=torch.float64) * 0.1
        eps_occ = -torch.rand(5, dtype=torch.float64) - 0.5
        eps_vir = torch.rand(6, dtype=torch.float64) + 0.1
        full = q._cpu_mp2_energy(B, eps_occ, eps_vir)
        monkeypatch.setattr(q, "_MP2_CHUNK_ELEMS", 2 * 5 * 6 * 6)  # chunk = 2 -> 2,2,1
        torch.testing.assert_close(q._cpu_mp2_energy(B, eps_occ, eps_vir), full)

    def test_chunked_over_j_bounds_t_block(self, monkeypatch):
        """When one i row's T (nocc·nvir²) exceeds the chunk, j is chunked too:
        same energy, and no einsum output above the chunk size."""
        import trntensor.quantum as q

        torch.manual_seed(4)
        B = torch.randn(7, 6, 5, dtype=torch.float64) * 0.1
        eps_occ = -torch.rand(7, dtype=torch.float64) - 0.5
        eps_vir = torch.rand(6, dtype=torch.float64) + 0.1
        full = q._cpu_mp2_energy(B, eps_occ, eps_vir)
        cap = 2 * 6 * 6  # under one i row (7 * 36): j blocks of 2
        monkeypatch.setattr(q, "_MP2_CHUNK_ELEMS", cap)
        seen = []
        real = torch.einsum

        def spy(eq, *ops):
            out = real(eq, *ops)
            seen.append(out.numel())
            return out

        monkeypatch.setattr(q.torch, "einsum", spy)
        got = q._cpu_mp2_energy(B, eps_occ, eps_vir)
        monkeypatch.setattr(q.torch, "einsum", real)
        torch.testing.assert_close(got, full)
        assert seen and max(seen) <= cap

    def test_shape_errors(self):
        B3 = torch.randn(3, 4, 5)
        eps_occ = torch.randn(3)
        eps_vir = torch.randn(4)

        with pytest.raises(ValueError, match="must be 3D"):
            trntensor.mp2_energy(torch.randn(3, 4), eps_occ, eps_vir)

        with pytest.raises(ValueError, match="eps_occ"):
            trntensor.mp2_energy(B3, torch.randn(2), eps_vir)

        with pytest.raises(ValueError, match="eps_vir"):
            trntensor.mp2_energy(B3, eps_occ, torch.randn(5))

    def test_public_api_matches_reference(self):
        torch.manual_seed(1)
        B = torch.randn(3, 4, 6) * 0.1
        eps_occ = -torch.arange(3, dtype=torch.float32) - 0.5
        eps_vir = torch.arange(4, dtype=torch.float32) + 0.5
        e_pub = trntensor.mp2_energy(B, eps_occ, eps_vir)
        e_ref = _cpu_mp2_energy(B, eps_occ, eps_vir)
        torch.testing.assert_close(e_pub, e_ref, atol=1e-6, rtol=1e-6)


class TestAoToMoTransformReference:
    def test_matches_fused_einsum(self):
        """The CPU reference is the fused einsum by construction —
        verify it also matches the two-step decomposed form.
        """
        torch.manual_seed(0)
        nbasis, nocc, nvir, naux = 8, 3, 5, 12
        eri = torch.randn(nbasis, nbasis, naux) * 0.1
        C_occ = torch.randn(nbasis, nocc)
        C_vir = torch.randn(nbasis, nvir)

        got = trntensor.ao_to_mo_transform(eri, C_occ, C_vir)

        # Two-step reference (materializes the intermediate).
        intermediate = torch.einsum("mi,mnP->inP", C_occ, eri)
        expected = torch.einsum("na,inP->iaP", C_vir, intermediate)
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)

    def test_composes_with_mp2_energy(self):
        """B = ao_to_mo_transform(eri, C_occ, C_vir); mp2_energy(B, ...) is
        the full DF-MP2 pipeline from AO integrals.
        """
        torch.manual_seed(2)
        nbasis, nocc, nvir, naux = 8, 3, 5, 12
        eri = torch.randn(nbasis, nbasis, naux) * 0.1
        C_occ = torch.randn(nbasis, nocc)
        C_vir = torch.randn(nbasis, nvir)
        eps_occ = -torch.sort(torch.rand(nocc))[0] - 0.5
        eps_vir = torch.sort(torch.rand(nvir))[0] + 0.1

        B = trntensor.ao_to_mo_transform(eri, C_occ, C_vir)
        assert B.shape == (nocc, nvir, naux)
        e = trntensor.mp2_energy(B, eps_occ, eps_vir)
        assert e.shape == ()
        assert torch.isfinite(e)

    def test_chunked_matches_unchunked(self, monkeypatch):
        """Chunking over i (bounded T memory) gives the same energy."""
        import trntensor.quantum as q

        torch.manual_seed(3)
        B = torch.randn(5, 6, 7, dtype=torch.float64) * 0.1
        eps_occ = -torch.rand(5, dtype=torch.float64) - 0.5
        eps_vir = torch.rand(6, dtype=torch.float64) + 0.1
        full = q._cpu_mp2_energy(B, eps_occ, eps_vir)
        monkeypatch.setattr(q, "_MP2_CHUNK_ELEMS", 2 * 5 * 6 * 6)  # chunk = 2 -> 2,2,1
        torch.testing.assert_close(q._cpu_mp2_energy(B, eps_occ, eps_vir), full)

    def test_shape_errors(self):
        eri = torch.randn(6, 6, 8)
        C_occ = torch.randn(6, 2)
        C_vir = torch.randn(6, 3)

        with pytest.raises(ValueError, match="must be 3D"):
            trntensor.ao_to_mo_transform(torch.randn(6, 6), C_occ, C_vir)

        with pytest.raises(ValueError, match="first two dims must match"):
            trntensor.ao_to_mo_transform(torch.randn(6, 7, 8), C_occ, C_vir)

        with pytest.raises(ValueError, match="C_occ"):
            trntensor.ao_to_mo_transform(eri, torch.randn(5, 2), C_vir)

        with pytest.raises(ValueError, match="C_vir"):
            trntensor.ao_to_mo_transform(eri, C_occ, torch.randn(7, 3))


class TestPackedAoToMo:
    """#54: packed (μ≥ν) three-centre integrals."""

    @staticmethod
    def _sym(nb, naux, seed=0, dtype=torch.float64):
        g = torch.Generator().manual_seed(seed)
        e = torch.randn(nb, nb, naux, generator=g, dtype=dtype)
        return 0.5 * (e + e.transpose(0, 1))

    def test_pack_tril_is_pyscf_order(self):
        e = self._sym(7, 3)
        pk = trntensor.pack_tril(e)
        assert pk.shape == (28, 3)
        expected = torch.cat([e[mu, : mu + 1] for mu in range(7)])  # trnblas.parallel.pack_tril
        assert torch.equal(pk, expected)
        assert torch.equal(pk[5 * 6 // 2 + 2], e[5, 2])

    def test_unpack_round_trip(self):
        e = self._sym(9, 4)
        assert torch.equal(trntensor.unpack_tril(trntensor.pack_tril(e), 9), e)
        with pytest.raises(ValueError, match="nbasis=8 needs 36"):
            trntensor.unpack_tril(trntensor.pack_tril(e), 8)

    @pytest.mark.parametrize("layout", ["rows", "pyscf", "pyscf_view"])
    def test_packed_matches_full(self, layout):
        nb, naux, nocc = 11, 5, 3
        e = self._sym(nb, naux)
        g = torch.Generator().manual_seed(1)
        C_occ = torch.randn(nb, nocc, generator=g, dtype=torch.float64)
        C_vir = torch.randn(nb, nb - nocc, generator=g, dtype=torch.float64)
        pk = trntensor.pack_tril(e)
        arg = {"rows": pk, "pyscf": pk.T.contiguous(), "pyscf_view": pk.T.contiguous().T}[layout]
        out = trntensor.ao_to_mo_transform(arg, C_occ, C_vir)
        assert torch.equal(out, trntensor.ao_to_mo_transform(e, C_occ, C_vir))

    def test_packed_shape_errors(self):
        C = torch.randn(6, 2)
        with pytest.raises(ValueError, match="npair = nbasis"):
            trntensor.ao_to_mo_transform(torch.randn(20, 4), C, C)
        with pytest.raises(ValueError, match="3D"):
            trntensor.ao_to_mo_transform(torch.randn(21), C, C)
        with pytest.raises(ValueError, match="C_occ must have shape"):
            trntensor.ao_to_mo_transform(torch.randn(6, 6, 4), torch.randn(5, 2), C)


class _AtenOutputs(TorchDispatchMode):
    """Records ``(op name, output bytes)`` of every aten op run under it whose
    output is a new allocation (views of an input are skipped)."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        ins = [*args, *kwargs.values()]
        held = {t.untyped_storage().data_ptr() for t in ins if isinstance(t, torch.Tensor)}
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() not in held:
                self.ops.append((str(func), t.numel() * t.element_size()))
        return out


class TestDfExchange:
    """#60: K = Σ_{iP} X X^T from packed (μ≥ν) integrals."""

    @staticmethod
    def _case(n=13, naux=7, nocc=4, seed=0):
        g = torch.Generator().manual_seed(seed)
        eri = torch.randn(n, n, naux, generator=g, dtype=torch.float64)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C = torch.randn(n, nocc, generator=g, dtype=torch.float64)
        X = torch.einsum("li,lnP->inP", C, eri)
        return eri, C, torch.einsum("imP,inP->mn", X, X)

    @pytest.mark.parametrize("layout", ["packed", "cderi", "full"])
    def test_matches_reference(self, layout):
        import trntensor

        eri, C, K = self._case()
        pk = trntensor.pack_tril(eri)
        B = {"packed": pk, "cderi": pk.T.contiguous(), "full": eri}[layout]
        out = trntensor.df_exchange(B, C, alpha=2.0)
        assert out.shape == (13, 13)
        torch.testing.assert_close(out, 2.0 * K)

    @pytest.mark.parametrize("layout", ["packed", "full"])
    @pytest.mark.parametrize(
        "budget",
        [
            20 * 20 * 8 * 4,  # aux blocks of 4 (9 = 3 + 3 + 3 after evening out)
            20 * 20 * 8,  # one aux column per block
            20 * 20 * 8 // 3,  # one column passes the budget: ν-split gathers too
        ],
    )
    def test_gather_blocks(self, monkeypatch, budget, layout):
        """Aux blocks, and ν-split gathers within one, give the same K."""
        import trntensor
        import trntensor.quantum as q

        eri, C, K = self._case(n=20, naux=9, nocc=3, seed=1)
        monkeypatch.setattr(q, "_DF_K_GATHER_BYTES", budget)
        B = trntensor.pack_tril(eri) if layout == "packed" else eri
        torch.testing.assert_close(trntensor.df_exchange(B, C), K)

    def test_block_plan(self, monkeypatch):
        """``_df_k_blocks`` is a pure function of the shapes (#157)."""
        import trntensor.quantum as q

        # alkane30, the #157 shape: 8 aux blocks of 441 (the last 439), each
        # 0.88 GiB of gathered square and of X; one gather per block.
        assert q._df_k_blocks(730, 730, 3526, 4) == (441, 833)
        # The SCF iterations' nocc=121 gets the same blocks (the square dominates).
        assert q._df_k_blocks(730, 121, 3526, 4) == (441, 833)
        # Small problems are one block: the former single GEMM.
        assert q._df_k_blocks(250, 41, 1206, 4)[0] == 1206
        # A C_occ wider than nbasis sizes the blocks by X.
        assert q._df_k_blocks(2000, 8000, 1000, 4)[0] == 16
        assert q._df_k_blocks(2000, 2000, 1000, 4)[0] == 67  # 15 blocks, the last 62
        # Evened out: 10 columns of at most 3 per block -> 4 blocks of 3.
        monkeypatch.setattr(q, "_DF_K_GATHER_BYTES", 3 * 8)
        assert q._df_k_blocks(1, 1, 10, 8) == (3, 1)
        # One column past the budget: ν rows split as well.
        monkeypatch.setattr(q, "_DF_K_GATHER_BYTES", 1000)
        assert q._df_k_blocks(20, 3, 9, 8) == (1, 6)

    @staticmethod
    def _working_set_case(form):
        import trntensor

        n, nocc, naux = 24, 24, 64
        g = torch.Generator().manual_seed(2)
        eri = torch.randn(n, n, naux, generator=g, dtype=torch.float64)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C = torch.randn(n, nocc, generator=g, dtype=torch.float64)
        B = trntensor.pack_tril(eri) if form == "packed" else eri
        return n, nocc, naux, eri, C, B

    @pytest.mark.parametrize("form", ["packed", "cderi", "full"])
    def test_aux_blocks_bound_the_working_set(self, monkeypatch, form):
        """#157: with a budget of 8 aux columns, no aten op on the aten route
        outputs more than the budget. X (nbasis·nocc·naux, here 8x the budget)
        is never materialised or concatenated, and one K GEMM runs per block.
        (The former form built X whole: at 730 / 730 / 3526 fp32, 7.5 GB.)"""
        import trntensor
        import trntensor.quantum as q

        n, nocc, naux, eri, C, B = self._working_set_case("full" if form == "full" else "packed")
        if form == "cderi":
            B = B.T.contiguous()
        budget = n * n * 8 * 8
        monkeypatch.setattr(q, "_DF_K_GATHER_BYTES", budget)
        assert n * nocc * naux * 8 == 8 * budget
        with _AtenOutputs() as rec:
            K = trntensor.df_exchange(B, C, alpha=2.0)
        assert max(nbytes for _f, nbytes in rec.ops) <= budget
        names = [f for f, _ in rec.ops]
        assert "aten.cat.default" not in names
        assert names.count("aten.mm.default") == naux // 8  # the K GEMMs
        X = torch.einsum("li,lnP->inP", C, eri)
        torch.testing.assert_close(K, 2.0 * torch.einsum("imP,inP->mn", X, X))

    @pytest.mark.parametrize("layout", ["packed", "cderi", "full"])
    def test_one_block_is_the_former_single_gemm(self, layout):
        """When one block covers naux (everything up to ~1 GiB per
        intermediate), the aten route is the former formulation bit for bit:
        one gather of the square, one einsum, one GEMM ``Xm Xmᵀ``."""
        import trntensor
        from trntensor.nki.dispatch import _tril_rows

        eri, C, _ = self._case(n=20, naux=9, nocc=5, seed=2)
        e32, C32 = eri.float(), C.float()
        pk = trntensor.pack_tril(e32)
        B = {"packed": pk, "cderi": pk.T.contiguous(), "full": e32}[layout]
        out = trntensor.df_exchange(B, C32, alpha=2.0)
        if layout == "full":
            X = torch.einsum("lvp,li->vip", e32, C32)
        else:
            src = pk if layout == "packed" else B.T  # df_exchange's (npair, naux) view
            sq = src.index_select(0, _tril_rows(20).reshape(-1)).reshape(20, 20, 9)
            X = torch.einsum("vlp,li->vip", sq, C32)
        Xm = X.reshape(20, -1)
        assert torch.equal(out, torch.matmul(Xm, Xm.T) * 2.0)

    @staticmethod
    def _gamma(k: int) -> float:
        u = 2.0**-24  # fp32 unit roundoff
        return k * u / (1 - k * u)

    @pytest.mark.parametrize("form", ["packed", "full"])
    def test_blocked_error_bound_vs_float64(self, monkeypatch, form):
        """#157: the blocked fp32 K is within the a-priori componentwise bound

            |K̂ - K| ≤ (2γ_n + γ_n² + (1 + γ_n)² γ_d) · |α| · A Aᵀ,
            A = |C|ᵀ|B| as (nbasis, nocc·naux),  d = nocc·w + nblk - 1

        of the float64 K of the same (fp32) inputs: γ_n for the half
        transform's n-term sums, and depth ``d`` for the block GEMMs of
        ``nocc·w`` terms added in ``nblk`` blocks. The former single GEMM had
        ``d = nocc·naux``, so the bound is no looser (its blocks are shorter
        sums). Both forms meet their bounds and agree within the two together.
        """
        import math

        import trntensor
        import trntensor.quantum as q

        n, nocc, naux = 24, 24, 64
        g = torch.Generator().manual_seed(9)
        eri = torch.randn(n, n, naux, generator=g)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        C = torch.randn(n, nocc, generator=g)
        B = trntensor.pack_tril(eri) if form == "packed" else eri
        e64, C64 = eri.double(), C.double()  # the fp32 inputs, exactly
        X = torch.einsum("li,lnP->niP", C64, e64).reshape(n, -1)
        K = 2.0 * X @ X.T
        A = torch.einsum("li,lnP->niP", C64.abs(), e64.abs()).reshape(n, -1)
        scale = 2.0 * A @ A.T
        gn = self._gamma(n)

        monkeypatch.setattr(q, "_DF_K_GATHER_BYTES", n * n * 4 * 7)
        w, _nv = q._df_k_blocks(n, nocc, naux, 4)
        nblk = math.ceil(naux / w)
        assert nblk == 10 and w == 7  # 9 blocks of 7, the last one 1
        Kb = trntensor.df_exchange(B, C, alpha=2.0).double()
        gb = 2 * gn + gn**2 + (1 + gn) ** 2 * self._gamma(nocc * w + nblk - 1)
        assert bool(((Kb - K).abs() <= gb * scale).all())
        assert float((Kb - K).abs().max() / K.abs().max()) < 1e-6

        monkeypatch.setattr(q, "_DF_K_GATHER_BYTES", 1 << 30)
        assert q._df_k_blocks(n, nocc, naux, 4)[0] == naux
        K1 = trntensor.df_exchange(B, C, alpha=2.0).double()
        g1 = 2 * gn + gn**2 + (1 + gn) ** 2 * self._gamma(nocc * naux)
        assert bool(((K1 - K).abs() <= g1 * scale).all())
        assert bool(((Kb - K1).abs() <= (gb + g1) * scale).all())

    @pytest.mark.parametrize("form", ["packed", "full"])
    def test_blocked_is_deterministic(self, monkeypatch, form):
        """Same inputs, same bits, run to run: the blocks are fixed by the
        shapes and added in order."""
        import trntensor
        import trntensor.quantum as q

        n, _nocc, _naux, _eri, C, B = self._working_set_case(form)
        B, C = B.float(), C.float()
        monkeypatch.setattr(q, "_DF_K_GATHER_BYTES", n * n * 4 * 5)
        outs = [trntensor.df_exchange(B, C, alpha=2.0) for _ in range(3)]
        assert all(torch.equal(outs[0], o) for o in outs[1:])

    def test_shape_errors(self):
        import trntensor

        eri, C, _ = self._case()
        with pytest.raises(ValueError):
            trntensor.df_exchange(torch.zeros(10, 7), C)
        with pytest.raises(ValueError):
            trntensor.df_exchange(eri[:, :5], C)
        with pytest.raises(ValueError):
            trntensor.df_exchange(trntensor.pack_tril(eri), C[:, 0])


class TestDfCoulomb:
    """#60: J = Σ_P B[:, P] (Σ_{λσ} D_λσ B[λσ, P]) from packed integrals."""

    @pytest.mark.parametrize("cderi", [False, True])
    def test_matches_reference(self, cderi):
        g = torch.Generator().manual_seed(5)
        n = 11
        eri = torch.randn(n, n, 6, generator=g, dtype=torch.float64)
        eri = 0.5 * (eri + eri.transpose(0, 1))
        D = torch.randn(n, n, generator=g, dtype=torch.float64)
        D = D + D.T
        pk = trntensor.pack_tril(eri)
        J = trntensor.df_coulomb(pk.T.contiguous() if cderi else pk, D)
        ref = torch.einsum("mnP,P->mn", eri, torch.einsum("lsP,ls->P", eri, D))
        torch.testing.assert_close(J, ref)
        # Packed weighted density in, packed J out.
        w = 2.0 * trntensor.pack_tril(D[:, :, None])[:, 0]
        r = torch.tril_indices(n, n)
        w[r[0] == r[1]] *= 0.5
        torch.testing.assert_close(
            trntensor.df_coulomb(pk, w), trntensor.pack_tril(ref[:, :, None])[:, 0]
        )

    def test_shape_errors(self):
        with pytest.raises(ValueError):
            trntensor.df_coulomb(torch.zeros(10, 3), torch.zeros(4, 5))
        with pytest.raises(ValueError):
            trntensor.df_coulomb(torch.zeros(10, 3), torch.zeros(11))
        with pytest.raises(ValueError):
            trntensor.df_coulomb(torch.zeros(4, 4, 3), torch.zeros(4, 4))


class _GatherSizes(torch.overrides.TorchFunctionMode):
    """Records the output bytes of every index_select."""

    def __init__(self):
        super().__init__()
        self.out_bytes = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in (torch.index_select, torch.Tensor.index_select):
            self.out_bytes.append(out.numel() * out.element_size())
        return out


class TestDeviceGatherBlocks:
    """On the neuron device at LNC=1, one index_select whose output passes
    4 GiB returns wrong data (#97). Device gathers are split into blocks of at
    most ``_GATHER_MAX_BYTES`` of output; the result is exact."""

    @pytest.fixture
    def small_limit(self, monkeypatch):
        import trntensor.quantum as q

        monkeypatch.setattr(q, "_gather_in_blocks", lambda t: True)  # CPU stands in
        monkeypatch.setattr(q, "_GATHER_MAX_BYTES", 4096)
        return 4096

    @pytest.mark.parametrize("nbasis,naux", [(9, 7), (16, 33), (23, 1)])
    def test_unpack_pack_blocked_exact(self, small_limit, nbasis, naux):
        e = torch.randn(nbasis, nbasis, naux)
        e = e + e.transpose(0, 1)
        with _GatherSizes() as m:
            pk = trntensor.pack_tril(e)
            full = trntensor.unpack_tril(pk, nbasis)
        assert torch.equal(full, e)
        assert torch.equal(pk, torch.cat([e[mu, : mu + 1] for mu in range(nbasis)]))
        # Every gather output is within the limit (or a single row past it).
        row = naux * e.element_size()
        assert m.out_bytes and max(m.out_bytes) <= max(small_limit, row)
        if nbasis * nbasis * row > small_limit:
            assert len(m.out_bytes) > 2  # actually split

    def test_rows_wider_than_limit(self, small_limit):
        from trntensor.quantum import _index_select_rows

        src = torch.randn(5, 2048)  # one row = 8 KiB > limit
        idx = torch.tensor([4, 0, 0, 3, 1])
        assert torch.equal(_index_select_rows(src, idx), src.index_select(0, idx))

    def test_cpu_is_one_gather(self, monkeypatch):
        import trntensor.quantum as q

        monkeypatch.setattr(q, "_GATHER_MAX_BYTES", 64)
        e = torch.randn(8, 8, 5)
        with _GatherSizes() as m:
            trntensor.unpack_tril(trntensor.pack_tril(e), 8)
        assert len(m.out_bytes) == 2  # host: one gather each, no split

    def test_default_limit_below_4gib(self):
        import trntensor.quantum as q

        assert q._GATHER_MAX_BYTES < 2**32
