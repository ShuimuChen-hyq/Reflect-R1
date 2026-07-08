from test_scrips.message_utils import (
    build_reflection_messages_v3,
    build_visual_trace_batch,
)


def test_build_visual_trace_batch_keeps_frames_and_appends_prompt():
    batch_messages = [[
        {"role": "system", "content": [{"type": "text", "text": "ignored"}]},
        {
            "role": "tool",
            "content": [
                {"type": "text", "text": "12.0s"},
                {"type": "image", "image": "frame-a"},
                {
                    "type": "text",
                    "text": "Here are selected frames. They are located at 12.0s.\n",
                },
            ],
        },
    ]]

    visual_trace_batch, flags = build_visual_trace_batch(
        batch_messages=batch_messages,
        questions_batch=["What happens?"],
        options_batch=[["A", "B"]],
    )

    assert flags == [True]
    user_content = visual_trace_batch[0][1]["content"]
    assert {"type": "text", "text": "12.0s"} in user_content
    assert {"type": "image", "image": "frame-a"} in user_content
    assert all(
        "Here are selected frames." not in item.get("text", "")
        for item in user_content
        if isinstance(item, dict)
    )
    assert "What happens?" in user_content[-1]["text"]


def test_build_reflection_messages_v3_preserves_history_and_duration():
    output_msgs = [[
        {"role": "system", "content": [{"type": "text", "text": "ignored"}]},
        {"role": "user", "content": [{"type": "text", "text": "full video"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "<answer>A</answer>"}]},
    ]]
    visual_trace_msgs = [[
        {"role": "system", "content": [{"type": "text", "text": "ignored"}]},
        {"role": "user", "content": [{"type": "text", "text": "12.0s"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "<answer>B</answer>"}]},
    ]]

    merged = build_reflection_messages_v3(
        output_msgs=output_msgs,
        visual_trace_msgs=visual_trace_msgs,
        questions_batch=["Which option is correct?"],
        options_batch=[["A", "B"]],
        durations_batch=[30.5],
    )

    assert merged[0][0]["role"] == "system"
    assert merged[0][1]["content"][0]["text"] == "Phase 1: Initial Answer"
    assert any(
        msg["role"] == "user"
        and msg["content"][0]["text"] == "Phase 2: Blind Verification"
        for msg in merged[0]
    )
    final_prompt = merged[0][-1]["content"][0]["text"]
    assert "30.5 seconds" in final_prompt
    assert "S2's answer quality depends on the frames S1 retrieved" in final_prompt
