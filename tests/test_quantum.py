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


class _GatherBounds(torch.overrides.TorchFunctionMode):
    """Records ``(source rows along dim, largest index, index count)`` for
    every index_select (the largest index is None on the meta device)."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in (torch.index_select, torch.Tensor.index_select):
            src, dim, idx = args[:3]
            top = int(idx.max()) if idx.numel() and idx.device.type != "meta" else None
            self.calls.append((src.shape[dim], top, idx.numel()))
        return func(*args, **(kwargs or {}))


class _AtenOps(torch.utils._python_dispatch.TorchDispatchMode):
    """The aten ops a call runs, in order."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))
        return func(*args, **(kwargs or {}))


def _aten_ops(fn) -> list:
    with _AtenOps() as m:
        fn()
    return m.ops


def _bits(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bit patterns, so NaN payloads and -0.0 compare too."""
    view = {4: torch.int32, 8: torch.int64, 2: torch.int16}[t.element_size()]
    return t.view(view) if t.is_floating_point() else t


class TestDeviceGatherWindows:
    """torch-neuronx bounds-checks gather indices in float32
    (aws-neuron/aws-neuron-sdk#1468), so an in-range index ``i`` raises when
    ``float32(i) >= float32(N)``: the last row(s) of a source with N > 2^24
    rows. Device gathers from such sources run in windows of
    ``_GATHER_EXACT_ROWS`` rows with rebased indices (#134). Here the CPU
    stands in for the device with 2^10-row windows, and every result must be
    bitwise that of the one ``index_select``."""

    W = 1 << 10

    @pytest.fixture
    def windows(self, monkeypatch):
        import trntensor.quantum as q

        monkeypatch.setattr(q, "_gather_in_windows", lambda t: True)  # CPU stands in
        monkeypatch.setattr(q, "_GATHER_EXACT_ROWS", self.W)
        return q

    @classmethod
    def _indices(cls, kind: str, n: int, g: torch.Generator) -> torch.Tensor:
        if kind == "random":
            return torch.randint(0, n, (3000,), generator=g)
        if kind == "sorted":
            return torch.randint(0, n, (3000,), generator=g).sort().values
        if kind == "repeated":
            return torch.tensor([n - 1, 0, n - 1, n - 1, 5, 5, n - 2] * 40)
        if kind == "boundary":  # the last rows, and both sides of every window edge
            edges = [e + d for e in range(cls.W, n, cls.W) for d in (-2, -1, 0, 1) if e + d < n]
            return torch.tensor([n - 1, n - 2, 0, *edges, n - 1])
        if kind == "boundary-sorted":
            return cls._indices("boundary", n, g).sort().values
        raise ValueError(kind)

    @staticmethod
    def _source(shape, g, dtype=torch.float32):
        src = torch.randn(*shape, generator=g).to(dtype)
        if dtype.is_floating_point:
            flat = src.view(-1)
            flat[-1], flat[-2], flat[0] = float("nan"), -0.0, float("inf")
        return src

    def _check(self, q, src, dim, idx):
        with _GatherBounds() as m:
            got = q._safe_index_select(src, dim, idx)
        ref = src.index_select(dim, idx)
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert torch.equal(_bits(got), _bits(ref))
        # No gather saw a source longer than a window or an index past it.
        assert m.calls and all(rows <= self.W and top < self.W for rows, top, _ in m.calls)
        return m.calls

    @pytest.mark.parametrize(
        "kind", ["random", "sorted", "repeated", "boundary", "boundary-sorted"]
    )
    @pytest.mark.parametrize("shape", [(1025,), (3 * 1024,), (5000,), (1025, 2), (5000, 3)])
    def test_matches_index_select_bitwise(self, windows, shape, kind):
        g = torch.Generator().manual_seed(shape[0] + len(shape))
        src = self._source(shape, g)
        idx = self._indices(kind, shape[0], g)
        calls = self._check(windows, src, 0, idx)
        touched = len(set((idx // self.W).tolist()))
        assert len(calls) == touched  # one gather per window an index falls in

    def test_sorted_runs_read_each_row_once(self, windows):
        """In-order windows gather their own runs: the gathers add up to the output."""
        g = torch.Generator().manual_seed(1)
        src = self._source((5000, 2), g)
        idx = self._indices("sorted", 5000, g)
        calls = self._check(windows, src, 0, idx)
        assert sum(k for *_, k in calls) == idx.numel()

    def test_unsorted_gathers_whole_index_set_per_window(self, windows):
        g = torch.Generator().manual_seed(2)
        src = self._source((5000,), g)
        idx = self._indices("random", 5000, g)
        calls = self._check(windows, src, 0, idx)
        assert [k for *_, k in calls] == [idx.numel()] * 5

    @pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16, torch.float16, torch.int64])
    def test_dtypes(self, windows, dtype):
        g = torch.Generator().manual_seed(3)
        src = self._source((3000, 2), g, dtype) if dtype.is_floating_point else None
        if src is None:
            src = torch.randint(-(2**62), 2**62, (3000, 2), generator=g, dtype=dtype)
        for kind in ("random", "boundary-sorted"):
            self._check(windows, src, 0, self._indices(kind, 3000, g))

    @pytest.mark.parametrize("dim", [1, -1])
    def test_other_dim(self, windows, dim):
        g = torch.Generator().manual_seed(4)
        src = self._source((3, 2500), g)
        for kind in ("random", "boundary-sorted"):
            self._check(windows, src, dim, self._indices(kind, 2500, g))

    def test_index_forms(self, windows):
        """int32 and 0-D indices, and an empty index, as the one op takes them."""
        g = torch.Generator().manual_seed(5)
        src = self._source((3000, 2), g)
        self._check(windows, src, 0, torch.randint(0, 3000, (500,), generator=g, dtype=torch.int32))
        self._check(windows, src, 0, torch.tensor(2999))
        empty = torch.empty(0, dtype=torch.int64)
        assert windows._safe_index_select(src, 0, empty).shape == (0, 2)

    def test_errors_as_index_select(self, windows):
        src = torch.randn(3000)
        for bad in (torch.tensor([3000]), torch.tensor([0, -1]), torch.tensor([2999, 3001])):
            with pytest.raises(IndexError, match="out of range"):
                windows._safe_index_select(src, 0, bad)
        with pytest.raises(IndexError, match="vector"):
            windows._safe_index_select(src, 0, torch.tensor([[1, 2]]))
        with pytest.raises(RuntimeError, match="int32 or int64"):
            windows._safe_index_select(src, 0, torch.tensor([1.0]))

    @staticmethod
    def _sites(e, D, C):
        n = e.shape[0]
        pk = trntensor.pack_tril(e)
        pw = trntensor.pack_density(D)
        return {
            "pack_tril": pk,
            "unpack_tril": trntensor.unpack_tril(pk, n),
            "pack_density": pw,
            "unpack_packed": trntensor.unpack_packed(pw, n),
            "df_coulomb": trntensor.df_coulomb(pk, D),
            "df_coulomb_packed": trntensor.df_coulomb(pk, pw),
            "df_exchange": trntensor.df_exchange(pk, C, alpha=2.0),
            "ao_to_mo_packed": trntensor.ao_to_mo_transform(pk, C[:, :2], C[:, 2:]),
        }

    @pytest.mark.parametrize("blocks", [False, True])
    def test_sites_bitwise(self, monkeypatch, blocks):
        """Every #134 site, windowed (n² = 2304 and npair = 1176 rows, both past
        the 1024-row window), gives the bits of the one-op run; with
        ``blocks`` the #97 output blocks are on as well."""
        import trntensor.quantum as q

        old = trntensor.get_backend()
        trntensor.set_backend("pytorch")
        try:
            n = 48
            g = torch.Generator().manual_seed(6)
            e = torch.randn(n, n, 3, generator=g)
            e = e + e.transpose(0, 1)
            D = torch.randn(n, n, generator=g)
            D = D + D.T
            C = torch.randn(n, 5, generator=g)
            ref = self._sites(e, D, C)
            monkeypatch.setattr(q, "_gather_in_windows", lambda t: True)
            monkeypatch.setattr(q, "_GATHER_EXACT_ROWS", self.W)
            if blocks:
                monkeypatch.setattr(q, "_gather_in_blocks", lambda t: True)
                monkeypatch.setattr(q, "_GATHER_MAX_BYTES", 4096)
            with _GatherBounds() as m:
                got = self._sites(e, D, C)
        finally:
            trntensor.set_backend(old)
        for k in ref:
            assert torch.equal(_bits(got[k]), _bits(ref[k])), k
        assert all(rows <= self.W and top < self.W for rows, top, _ in m.calls)
        # Each site gathered from a window of a longer source.
        assert sum(rows < self.W for rows, *_ in m.calls) >= 5

    # -- the one op stays the one op ----------------------------------------

    def test_default_window_is_2_24(self):
        import trntensor.quantum as q

        assert q._GATHER_EXACT_ROWS == 1 << 24

    def test_host_is_one_op(self, monkeypatch):
        """The host never windows: one index_select, whatever the threshold."""
        import trntensor.quantum as q

        monkeypatch.setattr(q, "_GATHER_EXACT_ROWS", 16)
        src, idx = torch.randn(100, 2), torch.tensor([99, 0, 98, 17])
        assert not q._gather_windowed(src)
        plain = _aten_ops(lambda: src.index_select(0, idx))
        assert plain == ["aten.index_select.default"]
        assert _aten_ops(lambda: q._safe_index_select(src, 0, idx)) == plain

    @pytest.mark.parametrize("shape", [(5000,), (5000, 7), (1 << 12, 3)])
    def test_small_device_source_is_one_op(self, monkeypatch, shape):
        """At the default threshold a device-sized source (CPU standing in)
        runs exactly the ops of ``src.index_select``, with the same bits."""
        import trntensor.quantum as q

        monkeypatch.setattr(q, "_gather_in_windows", lambda t: True)
        g = torch.Generator().manual_seed(7)
        src = torch.randn(*shape, generator=g)
        idx = torch.randint(0, shape[0], (2000,), generator=g)
        idx[0] = shape[0] - 1
        assert not q._gather_windowed(src)
        assert _aten_ops(lambda: q._safe_index_select(src, 0, idx)) == _aten_ops(
            lambda: src.index_select(0, idx)
        )
        assert torch.equal(q._safe_index_select(src, 0, idx), src.index_select(0, idx))

    def test_sites_one_gather_each_at_default_threshold(self, monkeypatch):
        """Today's sizes (CPU standing in for the device): one gather per site,
        no ``where`` or ``cat``."""
        import trntensor.quantum as q

        monkeypatch.setattr(q, "_gather_in_windows", lambda t: True)
        n = 40
        e = torch.randn(n, n, 3)
        e = e + e.transpose(0, 1)
        D = torch.randn(n, n)
        D = D + D.T
        pk, pw = trntensor.pack_tril(e), trntensor.pack_density(D)
        for fn, wheres in (
            (lambda: trntensor.pack_tril(e), 0),
            (lambda: trntensor.unpack_tril(pk, n), 0),
            (lambda: trntensor.pack_density(D), 1),  # its weights
            (lambda: trntensor.unpack_packed(pw, n), 0),
        ):
            ops = _aten_ops(fn)
            assert ops.count("aten.index_select.default") == 1
            assert sum(o.startswith("aten.where") for o in ops) == wheres
            assert not any(o.startswith(("aten.cat", "aten.narrow", "aten.slice")) for o in ops)
        ops = _aten_ops(lambda: trntensor.df_coulomb(pk, D))
        assert ops.count("aten.index_select.default") == 2  # pack D, unpack J

    @pytest.mark.parametrize("cols", [(), (2,)])
    def test_meta_device_at_default_threshold(self, cols):
        """A non-CPU source (meta: shapes only, no patching): 2^24 rows is one
        gather; 2^24 + 4096 rows is a 2^24-row window and a 4096-row one."""
        import trntensor.quantum as q

        n = 1 << 24
        with _GatherBounds() as m:
            q._safe_index_select(torch.empty(n, *cols, device="meta"), 0, torch.tensor([0, n - 1]))
        assert [rows for rows, *_ in m.calls] == [n]
        big = n + 4096
        for idx in ([0, n - 1, n, big - 2, big - 1], [big - 1, 0, big - 2, n]):
            with _GatherBounds() as m:
                out = q._safe_index_select(
                    torch.empty(big, *cols, device="meta"), 0, torch.tensor(idx)
                )
            assert [rows for rows, *_ in m.calls] == [n, 4096]
            assert out.shape == (5 if len(idx) == 5 else 4, *cols) and out.is_meta

    def test_pack_density_builds_window_indices_on_host(self, monkeypatch):
        """A windowed ``pack_density`` builds its indices on the host (the
        partition reads them there; on meta, a device-built index could not
        be read back at all). Unwindowed, they stay on ``D``'s device."""
        import trntensor.quantum as q

        D = torch.empty(40, 40, device="meta")
        assert trntensor.pack_density(D).shape == (820,)  # 1600 rows: one op
        monkeypatch.setattr(q, "_GATHER_EXACT_ROWS", self.W)
        with _GatherBounds() as m:
            assert trntensor.pack_density(D).shape == (820,)
        assert [rows for rows, *_ in m.calls] == [self.W, 1600 - self.W]

    @pytest.mark.parametrize("cols", [(), (2,)])
    def test_device_test_shape_on_host(self, monkeypatch, cols):
        """The device test's case at the default threshold, the CPU standing in:
        N = 2^24 + 4096 rows, indices including N-1 and N-2 (the rows
        torch-neuronx rejects) and both sides of 2^24."""
        import trntensor.quantum as q

        g = torch.Generator().manual_seed(8)
        n = (1 << 24) + 4096
        src = torch.randn(n, *cols, generator=g)
        edge = [n - 1, n - 2, (1 << 24) - 1, 1 << 24, 0]
        rand = torch.randint(0, n, (4000,), generator=g)
        with _GatherBounds() as m:
            q._safe_index_select(src, 0, rand)
        assert len(m.calls) == 1  # the host: one op
        monkeypatch.setattr(q, "_gather_in_windows", lambda t: True)
        for idx in (
            torch.cat([torch.tensor(edge), rand]),
            torch.cat([torch.tensor(edge), rand]).sort().values,
        ):
            with _GatherBounds() as m:
                got = q._safe_index_select(src, 0, idx)
            assert torch.equal(_bits(got), _bits(src.index_select(0, idx)))
            assert [rows for rows, *_ in m.calls] == [1 << 24, 4096]
