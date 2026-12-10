from app.runtime.models import chat_model, route_for
from app.schema import ModelProfile


def test_routing_reaches_openrouter_as_provider_preferences():
    fast = {"sort": "latency", "quantizations": ["fp4"]}
    p = ModelProfile(id="gemma", model="google/gemma-4-26b-a4b-it", routing=fast)
    route = route_for(p, {"gemma": "k"})
    assert route.provider == fast
    assert chat_model(route).extra_body["provider"] == fast


def test_no_routing_by_default_and_never_off_openrouter():
    assert route_for(ModelProfile(id="a", model="x/y"), {"a": "k"}).provider is None
    local = ModelProfile(id="b", model="m", provider="openai_compatible", base_url="http://localhost:1/v1",
                         routing={"sort": "latency"})
    assert route_for(local, {}).provider is None
