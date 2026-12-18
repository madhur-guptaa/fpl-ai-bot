"""ModelService runs all MLX work on one thread; callers on any thread get the stream back."""
import threading

import pytest

from fpl_bot import assistant


class _Resp:
    def __init__(self, text, n):
        self.text, self.generation_tokens, self.finish_reason = text, n, None


@pytest.fixture
def service(monkeypatch):
    calls = []

    def fake_load(name):
        calls.append(("load", threading.current_thread().name))
        return object(), object()

    def fake_stream_generate(model, tokenizer, prompt, max_tokens, sampler):
        calls.append(("generate", threading.current_thread().name))
        if prompt == "boom":
            raise RuntimeError("generation failed")
        for i in range(max_tokens):
            yield _Resp(f"t{i} ", i + 1)

    monkeypatch.setattr(assistant, "load", fake_load)
    monkeypatch.setattr(assistant, "stream_generate", fake_stream_generate)
    monkeypatch.setattr(assistant.ModelService, "_instance", None)
    return assistant.ModelService.get_instance(), calls


def test_load_and_generate_share_one_thread(service):
    svc, calls = service
    result = {}
    worker = threading.Thread(target=lambda: result.update(
        text="".join(r.text for r in svc.generate_stream("hi", max_tokens=3))))
    worker.start(); worker.join()
    assert result["text"] == "t0 t1 t2 "
    assert {thread for _, thread in calls} == {"mlx-worker"}


def test_errors_reach_the_caller(service):
    svc, _ = service
    with pytest.raises(RuntimeError, match="generation failed"):
        list(svc.generate_stream("boom", max_tokens=3))
    assert len(list(svc.generate_stream("ok", max_tokens=2))) == 2   # worker still serving


def test_abandoned_stream_does_not_block_the_next(service):
    svc, _ = service
    first = svc.generate_stream("long", max_tokens=10_000)
    next(first); first.close()
    assert len(list(svc.generate_stream("next", max_tokens=2))) == 2
