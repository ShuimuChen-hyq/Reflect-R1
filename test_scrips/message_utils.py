from reflect_r1.prompt.formatting import format_options


REFLECT_PROMPT_WITH_TOOLS = (
    "The interaction history above presents two distinct analysis phases:\n"
    "- Phase 1 (S1): Initial Answer. (Derived from the full video and tool-retrieved frames.)\n"
    "- Phase 2 (S2): Blind Verification (based solely on retrieved frames from Initial Answer).\n"
    "Your task is to arbitrate and determine the correct answer. You must actively retrieve video frames using the tool to verify the evidence before making your final decision.\n"
    "Note: S2's answer quality depends on the frames S1 retrieved. If S1's search was poor, S2 may be unreliable. Always prioritize your own tool-verified evidence over S2's conclusion.\n"
    "Start your reasoning by explicitly quoting the conclusions of S1 and S2 ('Extraction: S1=A, S2=B').\n"
    "You are PROHIBITED from answering directly in the first turn.\n"
    "Regardless of whether S1 and S2 agree or disagree, you MUST invoke the tool at least once to independently verify the key evidence or timestamp.\n"
    "Your output must follow the format: <think>Extraction: S1=..., S2=...Your reasoning process...</think><tool_call>Parameters</tool_call> or <think>...</think><answer>Your answer</answer>\n"
    "Question: {question}\n"
    "Options:\n{options}\n"
    "The video lasts for {duration} seconds.\n"
    "Please provide only the single option letter (e.g.,A, B, C, D, etc.) within the <answer></answer> tages.\n"
    "DO NOT output <answer></answer> tags in this turn. You MUST call a tool within <tool_call></tool_call> first.\n"
)

VISUAL_TRACE_PROMPT = (
    "You must ALWAYS conduct thorough reasoning inside <think> and </think> tags BEFORE answering the question.\n"
    "Provide your answer within <answer> </answer> tags. Your answer should be supported by evidence from the given frame.\n"
    "When you don't have enough visual information, please say 'I don't know'.\n"
    "Your output must follow the format: <think>Your reasoning process</think><answer>Your answer</answer>\n"
    "Question: {question}\n"
    "Options:\n{options}\n"
    "Answer with the option's letter from the given choices within <answer> </answer> tags.\n"
)

DEFAULT_ARBITRATION_SYSTEM_PROMPT = (
    "You are a critical reasoning arbitrator capable of analyzing multiple reasoning paths "
    "and deriving the most accurate conclusion through tool-assisted verification.\n"
)

DEFAULT_VISUAL_TRACE_SYSTEM_PROMPT = (
    "You are a strict Visual Evidence Analyst. Your task is to answer a multiple-choice "
    "question based STRICTLY on the provided video frames. When you don't have enough "
    "visual information, please say 'I don't know'."
)


def build_visual_trace_batch(batch_messages, questions_batch, options_batch):
    filtered_batch_messages = []
    has_visual_trace_batch = []

    for messages, question, options in zip(batch_messages, questions_batch, options_batch):
        content = []
        has_visual_trace = False

        for message in messages:
            if message["role"] != "tool":
                continue
            for item in message["content"]:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "text"
                    and item.get("text", "").startswith("Here are selected frames.")
                ):
                    continue
                content.append(item)
                if isinstance(item, dict) and item.get("type") in {"image", "video"}:
                    has_visual_trace = True

        content.append(
            {
                "type": "text",
                "text": VISUAL_TRACE_PROMPT.format(
                    question=question,
                    options=format_options(options),
                ),
            }
        )

        filtered_batch_messages.append(
            [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": DEFAULT_VISUAL_TRACE_SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": content,
                },
            ]
        )
        has_visual_trace_batch.append(has_visual_trace)

    return filtered_batch_messages, has_visual_trace_batch


def build_reflection_messages_v3(
    output_msgs,
    visual_trace_msgs,
    questions_batch,
    options_batch,
    durations_batch,
    tool_use_prompt="",
):
    reflection_messages = []
    system_text = DEFAULT_ARBITRATION_SYSTEM_PROMPT + tool_use_prompt

    for output_msg, visual_msg, question, options, duration in zip(
        output_msgs,
        visual_trace_msgs,
        questions_batch,
        options_batch,
        durations_batch,
    ):
        full_history = [msg for msg in output_msg if msg["role"] != "system"]
        visual_history = [msg for msg in visual_msg if msg["role"] != "system"]

        reflection_msg = [
            {
                "role": "system",
                "content": [{"type": "text", "text": system_text}],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": "Phase 1: Initial Answer"}],
            },
        ]
        reflection_msg.extend(full_history)
        reflection_msg.append(
            {
                "role": "user",
                "content": [{"type": "text", "text": "Phase 2: Blind Verification"}],
            }
        )
        reflection_msg.extend(visual_history)
        reflection_msg.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": REFLECT_PROMPT_WITH_TOOLS.format(
                            question=question,
                            options=format_options(options),
                            duration=duration,
                        ),
                    }
                ],
            }
        )
        reflection_messages.append(reflection_msg)

    return reflection_messages
