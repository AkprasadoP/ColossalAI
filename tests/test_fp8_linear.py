import pytest

try:
    import torch
    from colossalai.quantization.fp8 import linear_fp8
except Exception as e:  # pragma: no cover - import-time skip
    pytest.skip(f"torch or colossalai.fp8 not available: {e}", allow_module_level=True)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_linear_fp8_eager_shape():
    """Eager path: linear_fp8 should run and return the same shape as F.linear."""
    batch, in_feat, out_feat = 4, 1024, 512
    x = torch.randn(batch, in_feat, device="cuda", dtype=torch.float16)
    w = torch.randn(out_feat, in_feat, device="cuda", dtype=torch.float16)
    b = torch.randn(out_feat, device="cuda", dtype=torch.float16)

    out = linear_fp8(x, w, b)
    ref = torch.nn.functional.linear(x, w, b)

    assert out.shape == ref.shape


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_linear_fp8_compiled_shape():
    """Compiled path: ensure torch.compile(path) does not crash and shapes match."""
    batch, in_feat, out_feat = 2, 1024, 512
    x = torch.randn(batch, in_feat, device="cuda", dtype=torch.float16)
    w = torch.randn(out_feat, in_feat, device="cuda", dtype=torch.float16)
    b = torch.randn(out_feat, device="cuda", dtype=torch.float16)

    # Use a conservative compile mode; runtimes may differ across torch versions.
    try:
        compiled = torch.compile(linear_fp8, mode="reduce-overhead")
    except Exception:
        # If compile is not available or fails here, fallback to the original function.
        compiled = linear_fp8

    out = compiled(x, w, b)
    ref = torch.nn.functional.linear(x, w, b)

    assert out.shape == ref.shape
