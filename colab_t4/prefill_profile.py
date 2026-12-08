"""Profile a TRT model forward on its executor thread."""
from contextlib import contextmanager


@contextmanager
def forward_scope(profiler, cls, label):
    original = cls.forward

    def wrapped(self, *args, **kwargs):
        with profiler.record_function(label):
            return original(self, *args, **kwargs)

    cls.forward = wrapped
    try:
        yield
    finally:
        cls.forward = original


def profile_forward(torch, model, forward, *args, **kwargs):
    profiler = torch.profiler
    scopes = {"ple": type(model.embed_tokens_per_layer), "attention": type(model.layers[0].self_attn.attn)}
    with (
        forward_scope(profiler, scopes["ple"], "kv_bridge.ple"),
        forward_scope(profiler, scopes["attention"], "kv_bridge.attention"),
        profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA]) as profile,
    ):
        output = forward(*args, **kwargs)
    events = profile.key_averages()
    by_name = {event.key: event for event in events}
    costs = {}
    for scope in scopes:
        event = by_name.get(f"kv_bridge.{scope}")
        if event is None:
            raise RuntimeError(f"Profiler did not see the {scope} scope on the executor thread")
        costs[scope] = {"calls": event.count, "cpu_inclusive_ms": event.cpu_time_total / 1000,
                        "cuda_inclusive_ms": event.device_time_total / 1000}
    kernels = [event for event in events if event.device_type == torch.autograd.DeviceType.CUDA]
    if not kernels:
        raise RuntimeError("Profiler recorded no CUDA events")
    kernels.sort(key=lambda event: event.self_device_time_total, reverse=True)
    return output, {
        **costs,
        "named_gemm_cuda_ms": sum(event.self_device_time_total for event in kernels
                                 if any(tag in event.key.lower() for tag in ("gemm", "gemv", "matmul"))) / 1000,
        "gpu_ops": [{"name": event.key, "calls": event.count, "cuda_ms": event.self_device_time_total / 1000}
                    for event in kernels[:12]],
    }


def summarize_profile(length, chunks):
    return {
        "length": length,
        "chunks": chunks,
        "ple_cpu_inclusive_ms": sum(chunk["ple"]["cpu_inclusive_ms"] for chunk in chunks),
        "ple_cuda_inclusive_ms": sum(chunk["ple"]["cuda_inclusive_ms"] for chunk in chunks),
        "attention_cuda_inclusive_ms": sum(chunk["attention"]["cuda_inclusive_ms"] for chunk in chunks),
        "named_gemm_cuda_ms": sum(chunk["named_gemm_cuda_ms"] for chunk in chunks),
    }
