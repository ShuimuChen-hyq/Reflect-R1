import json
import os

import torch
import torch.distributed as dist
import tqdm
from torch.utils.data import DataLoader, Subset
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

try:
    from peft import PeftModel
except Exception:
    PeftModel = None

from reflect_r1.dataset import get_dataset_class
from reflect_r1.environment.video_env_stage_1 import VideoInteraction
from reflect_r1.prompt.tool_use import get_tool_use_prompt
from reflect_r1.utils import cleanup_ddp, merge_results, setup_ddp
from reflect_r1.utils.qwen_vl_utils import (
    process_vision_info,
    replace_vision_info_with_base64,
    replace_vision_info_with_placeholder,
)
from test_scrips.message_utils import (
    build_reflection_messages_v3,
    build_visual_trace_batch,
)
from test_scrips.runtime_utils import get_rank_indices, prepare_rank_output_dir


def normalize_tool_name_list(tool_name_list):
    if tool_name_list is None:
        return ["seek_video_frames"]
    if isinstance(tool_name_list, str):
        return [item.strip() for item in tool_name_list.split(",") if item.strip()]
    return list(tool_name_list)


@torch.no_grad()
def forward_model(data_batch, model, processor, max_new_tokens=2048):
    rank = dist.get_rank()
    device = f"cuda:{rank}"
    messages_batch = [item["messages"] for item in data_batch]
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages_batch,
        return_video_kwargs=True,
    )
    text_inputs = processor.apply_chat_template(
        messages_batch,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=text_inputs,
        images=image_inputs,
        videos=video_inputs,
        fps=video_kwargs["fps"],
        padding=True,
        return_tensors="pt",
        add_special_tokens=False,
    )
    inputs = inputs.to(device)
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids = [
        output_ids[i][len(inputs.input_ids[i]):]
        for i in range(len(output_ids))
    ]
    return processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )


def forward_model_with_env(
    data_batch,
    model,
    processor,
    tool_name_list,
    use_vllm=False,
    save_vision_info=False,
    **kwargs,
):
    env_stage1 = VideoInteraction(
        processor,
        model,
        max_turns=10,
        max_new_tokens_per_turn=512,
        use_vllm=use_vllm,
        avoid_mm_missing=True,
    )
    env_stage23 = VideoInteraction(
        processor,
        model,
        max_turns=10,
        max_new_tokens_per_turn=512,
        use_vllm=use_vllm,
        avoid_mm_missing=False,
    )

    messages_batch = [item["messages"] for item in data_batch]
    multimodal_cache_batch = [item["multimodal_cache"] for item in data_batch]
    questions_batch = [item["question"] for item in data_batch]
    options_batch = [item["options"] for item in data_batch]
    durations_batch = [item["duration"] for item in data_batch]

    stage1_outputs = env_stage1.generate(
        messages_batch,
        multimodal_cache=multimodal_cache_batch,
        **kwargs,
    )

    visual_trace_batch, has_visual_trace_batch = build_visual_trace_batch(
        batch_messages=stage1_outputs,
        questions_batch=questions_batch,
        options_batch=options_batch,
    )
    if not all(has_visual_trace_batch):
        raise RuntimeError(
            "At least one sample is missing tool-retrieved visual evidence. "
            f"flags={has_visual_trace_batch}"
        )

    stage2_outputs = env_stage23.generate(
        visual_trace_batch,
        multimodal_cache=multimodal_cache_batch,
        **kwargs,
    )

    reflection_messages = build_reflection_messages_v3(
        output_msgs=stage1_outputs,
        visual_trace_msgs=stage2_outputs,
        questions_batch=questions_batch,
        options_batch=options_batch,
        durations_batch=durations_batch,
        tool_use_prompt=get_tool_use_prompt(tool_name_list),
    )
    final_outputs = env_stage23.generate(
        reflection_messages,
        multimodal_cache=multimodal_cache_batch,
        **kwargs,
    )

    if save_vision_info:
        return replace_vision_info_with_base64(final_outputs)
    return replace_vision_info_with_placeholder(final_outputs)


def setup_model(model_base, lora_checkpoint=None):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local_rank}"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_base,
        torch_dtype=torch.bfloat16,
        use_sliding_window=True,
        attn_implementation="flash_attention_2",
        device_map=device,
    )
    if lora_checkpoint is not None:
        if PeftModel is None:
            raise RuntimeError("peft is required when lora_checkpoint is provided.")
        model = PeftModel.from_pretrained(model, lora_checkpoint)
        model = model.merge_and_unload()
    model.eval()
    model = model.to(device)
    processor = AutoProcessor.from_pretrained(model_base)
    return model, processor


def setup_vllm(model_base, limit_image_per_prompt=1024, limit_video_per_prompt=10):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)

    from vllm import LLM, SamplingParams

    model = LLM(
        model=model_base,
        revision=None,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.9,
        dtype="bfloat16",
        max_model_len=None,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        distributed_executor_backend="external_launcher",
        seed=local_rank,
        limit_mm_per_prompt={
            "image": limit_image_per_prompt,
            "video": limit_video_per_prompt,
        },
    )
    processor = AutoProcessor.from_pretrained(model_base)
    sampling_params = SamplingParams(
        n=1,
        repetition_penalty=1.0,
        max_tokens=512,
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        seed=42,
    )
    return model, processor, sampling_params


def main(
    input_path,
    save_path,
    data_root=".",
    model_base="Qwen/Qwen2.5-VL-7B-Instruct",
    prompt_template="v3_test",
    tool_name_list=None,
    use_env=True,
    use_vllm=False,
    batch_size=1,
    lora_checkpoint=None,
    dataset_type="lazy_dataset",
    num_data_workers=4,
    total_video_tokens=15360,
    max_frames=768,
    min_tokens=16,
    max_tokens=192,
    save_vision_info=False,
    append_time_instruction=False,
):
    setup_ddp()

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    dataset_class = get_dataset_class(dataset_type)
    tool_name_list = normalize_tool_name_list(tool_name_list)

    video_kwargs = {
        "total_pixels": total_video_tokens * 28 * 28,
        "min_pixels": min_tokens * 28 * 28,
        "max_pixels": max_tokens * 28 * 28,
        "max_frames": max_frames,
    }
    dataset = dataset_class(
        input_path,
        data_root,
        prompt_template=prompt_template,
        tool_name_list=tool_name_list,
        video_kwargs=video_kwargs,
        append_time_instruction=append_time_instruction,
    )

    if use_vllm:
        model, processor, sampling_params = setup_vllm(model_base)
    else:
        model, processor = setup_model(model_base, lora_checkpoint)
        sampling_params = None

    prepare_rank_output_dir(save_path, rank)
    dist.barrier()

    rank_dataset = Subset(dataset, get_rank_indices(len(dataset), rank, world_size))
    dataloader = DataLoader(
        rank_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_data_workers,
        collate_fn=lambda x: x,
    )

    local_save_path = os.path.join(save_path, f"rank{rank}.jsonl")

    with open(local_save_path, "w", encoding="utf-8") as writer:
        for data_batch in tqdm.tqdm(dataloader):
            if use_env:
                pred_batch = forward_model_with_env(
                    data_batch,
                    model,
                    processor,
                    tool_name_list=tool_name_list,
                    use_vllm=use_vllm,
                    save_vision_info=save_vision_info,
                    sampling_params=sampling_params,
                )
            else:
                pred_batch = forward_model(data_batch, model, processor)

            for data, pred in zip(data_batch, pred_batch):
                data["prediction"] = pred
                for key in [
                    "image_inputs",
                    "video_inputs",
                    "video_kwargs",
                    "messages",
                    "multimodal_cache",
                ]:
                    data.pop(key, None)
                writer.write(json.dumps(data, ensure_ascii=False) + "\n")
                writer.flush()

    dist.barrier()
    if rank == 0:
        merge_results(save_path)
    cleanup_ddp()


if __name__ == "__main__":
    import fire

    fire.Fire(main)
