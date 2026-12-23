from ai_cortex.context import SUMMARY_HEADER, ContextManager, estimate_tokens, render_transcript, turn_starts


def system():
    return {"role": "system", "content": "You are a test assistant."}


def turn(i, tool_output_chars=0, answer="done"):
    msgs = [{"role": "user", "content": f"request {i}"}]
    if tool_output_chars:
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "name": "read_file", "arguments": {"path": f"f{i}.txt"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "read_file", "content": f"fact-{i} " + "x" * tool_output_chars})
    msgs.append({"role": "assistant", "content": f"{answer} {i}"})
    return msgs


def conversation(turns, tool_output_chars):
    msgs = [system()]
    for i in range(turns):
        msgs += turn(i, tool_output_chars)
    return msgs


def assert_tool_pairs_intact(messages):
    open_ids = set()
    for m in messages:
        for call in m.get("tool_calls") or []:
            open_ids.add(call["id"])
        if m["role"] == "tool":
            assert m["tool_call_id"] in open_ids, "tool result without its call"
            open_ids.discard(m["tool_call_id"])
    assert not open_ids, "tool call without its result"


def test_under_budget_is_untouched():
    msgs = conversation(2, 100)
    out, notes = ContextManager(64000).fit(msgs)
    assert out is msgs and notes == []


def test_budget_is_capped_and_has_a_floor():
    assert ContextManager(65536).budget == 49152
    assert ContextManager(8192).budget == 4096
    assert ContextManager(1000).budget == 1024
    assert ContextManager(None).context_window == 32768


def test_turn_starts_ignore_nudges_and_summaries():
    msgs = [system(), {"role": "user", "kind": "summary", "content": "s"}, {"role": "user", "content": "q"},
            {"role": "user", "kind": "nudge", "content": "n"}]
    assert turn_starts(msgs) == [2]


def test_stage1_shortens_old_tool_outputs_but_not_current_turn():
    msgs = conversation(6, 6000) + turn(6, 3000)
    cm = ContextManager(10000)
    out, notes = cm.fit(msgs)
    assert notes and "shortened old tool outputs" in notes[0]
    assert cm.fits(out)
    old_tools = [m for m in out[:-3] if m["role"] == "tool"]
    assert all(m.get("compacted") and "more characters removed" in m["content"] for m in old_tools)
    assert all(m["content"].startswith(f"fact-") for m in old_tools)
    current_tool = out[-2]
    assert not current_tool.get("compacted") and len(current_tool["content"]) > 3000
    assert len(out) == len(msgs)
    assert_tool_pairs_intact(out)


def test_stage2_summarizes_older_turns_and_keeps_recent_ones():
    msgs = conversation(40, 200)
    seen = []

    def summarize(segment):
        seen.append(segment)
        return "- user asked 38 requests\n- fact-3 is important"

    cm = ContextManager(4000, summarize=summarize)
    out, notes = cm.fit(msgs)
    assert notes and "summarized earlier conversation" in notes[0]
    assert cm.fits(out)
    assert out[0]["role"] == "system"
    assert out[1]["kind"] == "summary" and out[1]["content"].startswith(SUMMARY_HEADER)
    assert "fact-3 is important" in out[1]["content"]
    assert [m["content"] for m in out if m["role"] == "user" and "kind" not in m] == ["request 38", "request 39"]
    assert seen[0][0]["content"] == "request 0"
    assert_tool_pairs_intact(out)


def test_stage3_drops_oldest_turns_when_summary_fails():
    msgs = conversation(40, 200)

    def broken(segment):
        raise RuntimeError("server down")

    cm = ContextManager(4000, summarize=broken)
    out, notes = cm.fit(msgs)
    assert any("dropped oldest messages" in n for n in notes)
    assert cm.fits(out)
    assert out[0]["role"] == "system"
    assert out[-1]["content"] == "done 39"
    assert_tool_pairs_intact(out)


def test_empty_summary_falls_back_to_dropping():
    cm = ContextManager(4000, summarize=lambda segment: "   ")
    out, notes = cm.fit(conversation(40, 200))
    assert any("dropped" in n for n in notes) and cm.fits(out)


def test_single_huge_turn_warns_instead_of_breaking():
    msgs = [system()] + turn(0, 0) + [{"role": "user", "content": "y" * 40000}]
    cm = ContextManager(4000)
    out, notes = cm.fit(msgs)
    assert out[-1]["content"] == "y" * 40000
    assert any("over the" in n for n in notes)


def test_rolling_summary_is_included_in_next_summary():
    cm = ContextManager(4000, summarize=lambda segment: "summary one")
    out, _ = cm.fit(conversation(40, 200))
    out += sum((turn(i, 200) for i in range(40, 80)), [])
    captured = []
    cm.summarize = lambda segment: captured.append(segment) or "summary two"
    out2, _ = cm.fit(out)
    assert captured[0][0]["kind"] == "summary"
    assert "summary two" in out2[1]["content"]
    assert "EARLIER SUMMARY: " in render_transcript(captured[0])


def test_estimate_counts_tools_and_calls():
    plain = estimate_tokens([{"role": "user", "content": "hi"}])
    with_tools = estimate_tokens([{"role": "user", "content": "hi"}], tools=[{"name": "x" * 700}])
    assert with_tools > plain + 150
