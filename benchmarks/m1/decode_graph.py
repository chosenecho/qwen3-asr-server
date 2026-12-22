"""Replay just the single-token HF language-model forward on the same static cache."""

import torch


def enable_graph(model):
    original_cache = model._prepare_static_cache
    state = {}

    def cache_for_batch(*args, **kwargs):
        size = kwargs["batch_size"]
        limit = kwargs["max_cache_len"]
        if size != state.get("size") or limit > state.get("limit", 0):
            state.clear()
            kwargs["max_cache_len"] = max(512, limit)
            state.update(
                size=size,
                limit=kwargs["max_cache_len"],
                cache=original_cache(*args, **kwargs),
                steps=0,
            )
        else:
            state["cache"].reset()
        return state["cache"]

    lm = model.model.language_model
    original = lm.forward

    def forward(**kwargs):
        if kwargs["inputs_embeds"].shape[1] != 1:
            return original(**kwargs)
        assert kwargs["cache"] is state["cache"]
        if state["steps"] < 3:
            state["steps"] += 1
            return original(**kwargs)
        if "graph" not in state:
            graph = torch.cuda.CUDAGraph()
            static = {
                k: v.clone() if torch.is_tensor(v) else v for k, v in kwargs.items()
            }
            print(
                "capture",
                [
                    (k, tuple(v.shape) if torch.is_tensor(v) else type(v).__name__)
                    for k, v in static.items()
                ],
                flush=True,
            )
            if isinstance(static.get("attention_mask"), dict):
                static["attention_mask"] = {
                    k: v.clone() for k, v in kwargs["attention_mask"].items()
                }
            with torch.cuda.graph(graph):
                out = original(**static)
            state.update(graph=graph, static=static, out=out)
        for k, v in kwargs.items():
            if torch.is_tensor(v):
                target = state["static"][k]
                assert target.shape == v.shape
                target.copy_(v)
            elif isinstance(v, dict):
                for sub, x in v.items():
                    target = state["static"][k][sub]
                    assert target.shape == x.shape
                    target.copy_(x)
        state["graph"].replay()
        return state["out"]

    model._prepare_static_cache = cache_for_batch
    lm.forward = forward
    model.generation_config.cache_implementation = "static"
    model.generation_config.disable_compile = True
