"""The model that actually answered is recorded per call and survives the cache."""
from agentrecovery.runner import ModelConfig, ModelRunner, models_from_payload


def test_payload_models():
    assert models_from_payload({"modelUsage": {"m": {}}}) == "m"


def test_model_recorded_and_cached(tmp_path):
    runner = ModelRunner(tmp_path, ModelConfig(model="claude-sonnet-5-5"))

    def fake(prompt):
        runner._last.model = "claude-sonnet-5-5"
        return ("look", 0.01, 0.1, None)

    runner._invoke = fake
    first = runner.complete("p")
    again = ModelRunner(tmp_path, ModelConfig(model="claude-sonnet-5-5"), offline=True).complete("p")
    assert first.model == again.model == "claude-sonnet-5-5" and again.cached
