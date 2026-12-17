"""On-device tests for #134: gathers from sources of more than 2^24 rows.

torch-neuronx bounds-checks gather indices in float32
(aws-neuron/aws-neuron-sdk#1468): an in-range index ``i`` is rejected with
"index out of range" whenever ``float32(i) >= float32(N)``. At N = 2^24 + 4096
that is N-1; at N = 2^25 + 8, N-1 and N-2. The gather itself is exact.
``trntensor.quantum._safe_index_select`` takes such gathers in windows of 2^24
rows with rebased indices.

For the next hardware window, at LNC=2 and at LNC=1:

    NEURON_LOGICAL_NC_CONFIG=2 pytest tests/test_neuron_gather_window.py -m neuron -v -s
    NEURON_LOGICAL_NC_CONFIG=1 pytest tests/test_neuron_gather_window.py -m neuron -v -s

- ``test_windowed_gather_exact``: (N,) and (N, 2) float32 sources at
  N = 2^24 + 4096, and (N,) at N = 2^25 + 8, gathered with ~4000 indices that
  include N-1, N-2 and both sides of every window edge. Sorted (contiguous
  runs) and unsorted (masked windows), indices on the host or the device.
  Bitwise against the host.
- ``test_sites_windowed``: every #134 site at nbasis 48 with the window
  patched to 2^10 rows on the device, bitwise against the same calls as one
  op. Small index sets, so it compiles in seconds.
- ``test_one_op_path_unchanged``: below 2^24 rows the helper runs the same
  aten ops as the plain ``index_select``, in the same time (medians printed;
  ``TRNTENSOR_GATHER_TIMING_NBASIS`` sets the sizes, default 64,128).
- ``test_one_op_rejects_last_rows`` (last in the file): the same gathers as
  one op raise. This is the upstream canary: when it fails, the installed
  torch-neuronx has fixed #1468 and the windows can be retired.
- ``TestSitesAtScale``: the sites at their real sizes past 2^24 (nbasis 4100
  to 5800). Opt-in with ``TRNTENSOR_GATHER_SITE_TESTS=1``: the tril index sets
  have 8-34 million entries, and on SDK 2.33 a device gather with 1.4 million
  indices compiled for over 40 minutes (trnsci/trnsolver#87).
"""

from __future__ import annotations

import os
import statistics
import time

import pytest
import torch

import trntensor
import trntensor.quantum as q
from trntensor.nki import HAS_NKI
from trntensor.nki.dispatch import _get_dispatch_path, _tril_rows, _use_simulator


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

DEV = "neuron"
EXACT = 1 << 24
N1 = EXACT + 4096  # one op rejects N-1
N2 = 2 * EXACT + 8  # one op rejects N-1 and N-2


def _sync():
    torch.neuron.synchronize()


def _case(n, cols, order, seed=0):
    g = torch.Generator().manual_seed(seed)
    src = torch.randn(n, *cols, generator=g)
    edges = [e + d for e in range(EXACT, n, EXACT) for d in (-2, -1, 0, 1) if e + d < n]
    idx = torch.cat(
        [torch.tensor([n - 1, n - 2, 0, *edges, n - 1]), torch.randint(0, n, (4000,), generator=g)]
    )
    return src, (idx.sort().values if order == "sorted" else idx)


@pytest.mark.parametrize("idx_on", ["host", "device"])
@pytest.mark.parametrize("order", ["sorted", "unsorted"])
@pytest.mark.parametrize(
    "n,cols", [(N1, ()), (N1, (2,)), (N2, ())], ids=["2^24+4096", "2^24+4096x2", "2^25+8"]
)
def test_windowed_gather_exact(n, cols, order, idx_on):
    src, idx = _case(n, cols, order)
    d_src = src.to(DEV)
    assert q._gather_windowed(d_src)
    got = q._safe_index_select(d_src, 0, idx if idx_on == "host" else idx.to(DEV))
    assert got.device.type == DEV
    assert torch.equal(got.cpu(), src.index_select(0, idx))


def _sites(e, D, C):
    n = e.shape[0]
    pk = trntensor.pack_tril(e)
    pw = trntensor.pack_density(D)
    out = {
        "pack_tril": pk,
        "unpack_tril": trntensor.unpack_tril(pk, n),
        "pack_density": pw,
        "unpack_packed": trntensor.unpack_packed(pw, n),
        "df_coulomb": trntensor.df_coulomb(pk, D),
        "df_exchange": trntensor.df_exchange(pk, C, alpha=2.0),
    }
    _sync()
    return {k: v.cpu() for k, v in out.items()}


def test_sites_windowed(monkeypatch):
    """Every site through the device windows (n² = 2304 and npair = 1176 rows
    against 1024-row windows): the bits of the one-op device run, and the
    gathers themselves (pack/unpack) the bits of the host."""
    monkeypatch.setenv("TRNTENSOR_DF_COULOMB", "aten")
    monkeypatch.setenv("TRNTENSOR_DF_EXCHANGE", "aten")
    n = 48
    g = torch.Generator().manual_seed(1)
    e = torch.randn(n, n, 3, generator=g)
    e = e + e.transpose(0, 1)
    D = torch.randn(n, n, generator=g)
    D = D + D.T
    C = torch.randn(n, 5, generator=g)
    dev = (e.to(DEV), D.to(DEV), C.to(DEV))
    one_op = _sites(*dev)
    monkeypatch.setattr(q, "_GATHER_EXACT_ROWS", 1 << 10)
    assert q._gather_windowed(dev[0].reshape(n * n, 3))
    windowed = _sites(*dev)
    host = _sites(e, D, C)
    for k in one_op:
        assert torch.equal(windowed[k], one_op[k]), k
    for k in ("pack_tril", "unpack_tril", "pack_density", "unpack_packed"):
        assert torch.equal(windowed[k], host[k]), k


class _AtenOps(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))
        return func(*args, **(kwargs or {}))


def _median_ms(fn, reps=20):
    for _ in range(3):
        fn()
    _sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        _sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3


def _gather_case(name, n, naux, g):
    """``(src, idx)`` of one #134 site's gather at nbasis ``n`` (host tensors)."""
    r = torch.tril_indices(n, n)
    npair = n * (n + 1) // 2
    if name == "pack_density":
        return torch.randn(n * n, generator=g), r[0] * n + r[1]
    if name == "unpack_packed":
        return torch.randn(npair, generator=g), _tril_rows(n).reshape(-1)
    if name == "pack_tril":
        return torch.randn(n * n, naux, generator=g), r[0] * n + r[1]
    return torch.randn(npair, naux, generator=g), _tril_rows(n).reshape(-1)  # unpack_tril


# nbasis for the timing check. The default keeps the index sets small (4k-16k
# entries) so they compile fast; e.g. "64,128,1658" adds a today-size case if
# the window has time for its compile.
_TIMING_NBASIS = [
    int(s) for s in os.environ.get("TRNTENSOR_GATHER_TIMING_NBASIS", "64,128").split(",")
]


@pytest.mark.parametrize("name", ["pack_density", "unpack_packed", "pack_tril", "unpack_tril"])
@pytest.mark.parametrize("n", _TIMING_NBASIS)
def test_one_op_path_unchanged(name, n):
    """Below 2^24 rows the helper is the plain gather: the same aten ops, the
    same bits, and the same time (median of 20 within 10% + 0.2 ms)."""
    src, idx = _gather_case(name, n, 64, torch.Generator().manual_seed(2))
    d_src = src.to(DEV)
    assert not q._gather_windowed(d_src)
    with _AtenOps() as m_new:
        new = q._safe_index_select(d_src, 0, idx)
    with _AtenOps() as m_old:
        old = d_src.index_select(0, idx.to(DEV))
    assert m_new.ops == m_old.ops
    assert torch.equal(new.cpu(), old.cpu())
    t_new = _median_ms(lambda: q._safe_index_select(d_src, 0, idx))
    t_old = _median_ms(lambda: d_src.index_select(0, idx.to(DEV)))
    print(f"\n{name} n={n}: helper {t_new:.3f} ms, plain index_select {t_old:.3f} ms")
    assert t_new <= 1.10 * t_old + 0.2


_AT_SCALE = os.environ.get("TRNTENSOR_GATHER_SITE_TESTS", "").lower() in ("1", "true", "yes")


@pytest.mark.skipif(not _AT_SCALE, reason="set TRNTENSOR_GATHER_SITE_TESTS=1 (long compiles)")
class TestSitesAtScale:
    """The sites at their real sizes past 2^24 rows, bitwise against the host."""

    def test_pack_density(self):
        n = 4100  # n² = 16,810,000 rows: two sorted runs
        D = torch.randn(n, n, generator=torch.Generator().manual_seed(3))
        D = D + D.T
        assert torch.equal(trntensor.pack_density(D.to(DEV)).cpu(), trntensor.pack_density(D))

    def test_unpack_packed(self):
        n = 5800  # npair = 16,822,900 rows: two masked windows of 33.6M indices
        jp = torch.randn(n * (n + 1) // 2, generator=torch.Generator().manual_seed(4))
        assert torch.equal(
            trntensor.unpack_packed(jp.to(DEV), n).cpu(), trntensor.unpack_packed(jp, n)
        )

    def test_pack_tril_4200(self):
        """17,640,000 rows of the square, 64 aux columns: a 2.26 GB output in
        two #97 blocks, windows inside each block. Estimated peak device
        memory: eri (4.52 GB) + 2 x output (4.52 GB) = 9.0 GB."""
        n, naux = 4200, 64
        e = torch.randn(n, n, naux, generator=torch.Generator().manual_seed(5))
        assert torch.equal(trntensor.pack_tril(e.to(DEV)).cpu(), trntensor.pack_tril(e))

    def test_df_coulomb(self, monkeypatch):
        """Dense D at nbasis 5800: the D gather (33,640,000 rows, three sorted
        runs) and the J unpack (16,822,900 rows, masked). Integer data, so the
        GEMVs are exact and the result compares bitwise."""
        monkeypatch.setenv("TRNTENSOR_DF_COULOMB", "aten")
        n = 5800
        npair = n * (n + 1) // 2
        g = torch.Generator().manual_seed(6)
        B = torch.zeros(npair, 1)
        B[
            torch.cat(
                [torch.tensor([npair - 1, npair - 2]), torch.randint(0, npair, (60,), generator=g)]
            )
        ] = 1.0
        D = torch.randint(-1, 2, (n, n), generator=g).float()
        D = torch.tril(D) + torch.tril(D, -1).T
        got = trntensor.df_coulomb(B.to(DEV), D.to(DEV))
        assert torch.equal(got.cpu(), trntensor.df_coulomb(B, D))


# The canary runs last: a device gather that raises might disturb later tests.
@pytest.mark.parametrize(
    "n,cols,bad",
    [(N1, (), [N1 - 1]), (N1, (2,), [N1 - 1]), (N2, (), [N2 - 1]), (N2, (), [N2 - 2])],
    ids=["2^24+4096:N-1", "2^24+4096x2:N-1", "2^25+8:N-1", "2^25+8:N-2"],
)
def test_one_op_rejects_last_rows(monkeypatch, n, cols, bad):
    """Without the windows (threshold raised past N) the gather raises at the
    rows float32 rounds up to N (aws-neuron/aws-neuron-sdk#1468)."""
    src, _ = _case(n, cols, "sorted")
    d_src = src.to(DEV)
    monkeypatch.setattr(q, "_GATHER_EXACT_ROWS", 1 << 62)
    assert not q._gather_windowed(d_src)
    if n == N1:  # float32(N-2) = N-2 < N here: one op takes it
        ok = q._safe_index_select(d_src, 0, torch.tensor([n - 2, 0])).cpu()
        assert torch.equal(ok, src[[n - 2, 0]])
    with pytest.raises(Exception) as err:
        q._safe_index_select(d_src, 0, torch.tensor([0, 5, *bad])).cpu()
        _sync()
    assert "range" in str(err.value).lower() or "bound" in str(err.value).lower()
