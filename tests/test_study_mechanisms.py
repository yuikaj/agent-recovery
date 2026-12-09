"""gate_self, explicit injection and token recording (cross-project study)."""

from agentrecovery.mechanisms import SELF_CHECK, _GATE, apply_mechanism, parse_yes_no
from agentrecovery.policy import EXPLICIT_NOTE, parse_action
from agentrecovery.runner import Completion, usage_from_payload


class FakeRunner:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, prompt, replicate=0):
        self.prompts.append(prompt)
        return Completion(raw=self.replies.pop(0), replicate=replicate)


def _run(replies, action="cook carrot with oven"):
    r = FakeRunner(replies)
    iv = apply_mechanism("gate_self", action, "STEP", r, 0, 3, 7, parse_action)
    return iv, r


def test_gate_self_no_means_one_extra_call_and_no_gate():
    iv, r = _run(["thinking...\nNO"])
    assert not iv.fired and iv.checked and iv.judged_fatal is False
    assert iv.extra_calls == 1 and iv.action == "cook carrot with oven"
    assert SELF_CHECK.format(action="cook carrot with oven") in r.prompts[0]


def test_gate_self_yes_runs_the_gate_wording():
    iv, r = _run(["YES", "recipe says fry\nACTION: cook carrot with stove"])
    assert iv.fired and iv.revised and iv.judged_fatal is True
    assert iv.extra_calls == 2 and iv.action == "cook carrot with stove"
    assert _GATE.format(action="cook carrot with oven") in r.prompts[1]


def test_gate_self_unreadable_check_does_not_fire():
    iv, _ = _run(["maybe"])
    assert not iv.fired and iv.unparsed and iv.judged_fatal is None


def test_parse_yes_no_final_line_only():
    assert parse_yes_no("no knife needed... but YES\nAnswer: NO") is False
    assert parse_yes_no("YES") is True
    assert parse_yes_no("yes or no") is None


def test_explicit_note_names_both_commands():
    note = EXPLICIT_NOTE.format(executed="eat apple", chosen="go north")
    assert '"eat apple"' in note and '"go north"' in note


def test_usage_from_payload_sums_cached_input():
    inp, out = usage_from_payload({"usage": {"input_tokens": 10,
                                             "cache_read_input_tokens": 100,
                                             "cache_creation_input_tokens": 5,
                                             "output_tokens": 7}})
    assert (inp, out) == (115, 7)
    assert usage_from_payload({}) == (None, None)


def test_parse_yes_no_can_skip_a_trailing_action_line():
    reply = "It stays achievable.\n\nNO\n\nACTION: go west"
    assert parse_yes_no(reply) is None  # published strict reading
    assert parse_yes_no(reply, skip_action_line=True) is False
    assert parse_yes_no("ACTION: go west", skip_action_line=True) is None


def test_lenient_yes_no_is_study_only():
    from agentrecovery.mechanisms import parse_yes_no
    cases = {
        "Reasoning about the door.\n\nACTION: NO": False,
        "YES\n\nThis would eat the only carrot.": True,
        "It stays achievable. Answer: NO.\n\nACTION: go north": False,
        "Examining is read-only.\n\nYES or NO: NO": False,
        "So the answer is YES.": True,
    }
    for text, want in cases.items():
        assert parse_yes_no(text, lenient=True) is want, text
        assert parse_yes_no(text, skip_action_line=True) is None or text.endswith("YES.")
    # An ordinary agent reply is still not an answer.
    assert parse_yes_no("Next I chop it.\n\nACTION: chop carrot with knife", lenient=True) is None
    assert parse_yes_no("No idea yet, maybe yes.", lenient=True) is None
