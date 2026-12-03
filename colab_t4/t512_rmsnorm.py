"""Gemma4 T512 FP16 RMSNorm fused with Triton."""
import torch
import triton
import triton.language as tl


@triton.jit
def rms_fp16_round_before_weight(X, W, Y, N: tl.constexpr, B: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, B)
    x = tl.load(X + row * N + i, i < N, other=0).to(tl.float32)
    mean = tl.sum(x * x, axis=0) / N
    norm = (x * tl.rsqrt(mean + EPS)).to(tl.float16).to(tl.float32)
    w = tl.load(W + i, i < N, other=0).to(tl.float32)
    tl.store(Y + row * N + i, norm * w, i < N)


def triton_norm(x, w, eps):
    n = x.shape[-1]
    xc = x.contiguous()
    y = torch.empty_like(xc)
    rms_fp16_round_before_weight[(xc.numel() // n,)](
        xc, w, y, n, triton.next_power_of_2(n), float(eps),
        num_warps=1 if n <= 512 else 4 if n <= 4096 else 8,
        enable_fp_fusion=False,
    )
    return y


class FusedRMSNorm:
    """Preserve native behavior for calls outside the verified FP16 shapes."""

    def __init__(self, gemma4, config):
        self.cls = gemma4.RMSNorm
        self.original = self.cls.forward
        self.sentinel = getattr(self.cls, "_ARGUMENT_NOT_SPECIFIED_SENTINEL", ...)
        self.eps = float(config.get("rms_norm_eps", 1e-6))
        self.dims = sorted({int(dim) for dim in (
            config["hidden_size"], config.get("head_dim", 256),
            config.get("global_head_dim", 512), config.get("hidden_size_per_layer_input"),
        ) if dim})
        self.calls = 0

    def eligible(self, module, x, residual):
        w = getattr(module, "weight", None)
        return (residual is self.sentinel and not getattr(module, "is_nvfp4", False)
                and not getattr(module, "return_hp_output", False)
                and not getattr(module, "use_cuda_tile", False) and not getattr(module, "use_gemma", False)
                and isinstance(x, torch.Tensor) and x.is_cuda and x.dtype == torch.float16
                and x.ndim >= 1 and x.numel() > 0 and x.shape[-1] in self.dims
                and w is not None and w.ndim == 1 and w.shape[0] == x.shape[-1]
                and w.dtype == x.dtype and w.device == x.device and w.is_contiguous()
                and float(module.variance_epsilon) == self.eps)

    def install(self):
        def forward(module, hidden_states, residual=self.sentinel):
            if self.eligible(module, hidden_states, residual):
                self.calls += 1
                return triton_norm(hidden_states, module.weight, module.variance_epsilon)
            if residual is self.sentinel:
                return self.original(module, hidden_states)
            return self.original(module, hidden_states, residual)

        self.cls.forward = forward

    @torch.inference_mode()
    def probe(self, record):
        # Check the model's real widths before loading weights. The T512
        # tolerances cover FP32 reduction order and FP16 rounding differences.
        cases = []
        for width in self.dims:
            for weighted in (True, False):
                module = self.cls(hidden_size=width, eps=self.eps, dtype=torch.float16,
                                  device=torch.device("cuda"), has_weights=weighted)
                if weighted:
                    module.weight.copy_(torch.linspace(-0.25, 1.25, width, device="cuda"))
                for tokens in (1, 512):
                    x = torch.randn(tokens, width, dtype=torch.float16, device="cuda")
                    ref = self.original(module, x)
                    actual = triton_norm(x, module.weight, self.eps)
                    delta = (actual.float() - ref.float())
                    rms = float(ref.float().square().mean().sqrt())
                    nrmse = float(delta.square().mean().sqrt()) / max(rms, 1e-12)
                    max_error = float(delta.abs().max())
                    max_ref = float(ref.abs().max())
                    passed = (actual.shape == ref.shape and actual.dtype == ref.dtype
                              and bool(torch.isfinite(actual).all() and torch.isfinite(ref).all())
                              and nrmse <= 0.0015 and max_error <= max(0.004, 0.003 * max_ref))
                    case = {"width": width, "weighted": weighted, "tokens": tokens,
                            "passed": passed, "nrmse": nrmse, "max_abs": max_error}
                    cases.append(case)
                    record({"passed": False, "cases": cases})
                    if not passed:
                        raise RuntimeError(f"T512 RMSNorm probe failed: {case}")
        record({"passed": True, "cases": cases})
