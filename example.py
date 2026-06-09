import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM


def main():

    model1 = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B", 
    device_map="auto", 
    torch_dtype="auto"
    )
    first_block = model1.model.layers[0]
    print("\n--- Qwen3-0.6B 第一个 Transformer Block 结构 ---")
    print(first_block)
    #--- Qwen3-0.6B 第一个 Transformer Block 结构 ---
    #Qwen3DecoderLayer(
    #  (self_attn): Qwen3Attention(
    #    (q_proj): Linear(in_features=1024, out_features=2048, bias=False)
    #    (k_proj): Linear(in_features=1024, out_features=1024, bias=False)
    #    (v_proj): Linear(in_features=1024, out_features=1024, bias=False)
    #    (o_proj): Linear(in_features=2048, out_features=1024, bias=False)
    #    (q_norm): Qwen3RMSNorm((128,), eps=1e-06)
    #    (k_norm): Qwen3RMSNorm((128,), eps=1e-06)
    #  )
    #  (mlp): Qwen3MLP(
    #    (gate_proj): Linear(in_features=1024, out_features=3072, bias=False)
    #    (up_proj): Linear(in_features=1024, out_features=3072, bias=False)
    #    (down_proj): Linear(in_features=3072, out_features=1024, bias=False)
    #    (act_fn): SiLUActivation()
    #  )
    #  (input_layernorm): Qwen3RMSNorm((1024,), eps=1e-06)
    #  (post_attention_layernorm): Qwen3RMSNorm((1024,), eps=1e-06)
    #)

    path = os.path.expanduser("./huggingface/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    #这里是什么意思：这里是将每个prompt应用一个聊天模板，模板中包含一个用户角色和一个内容字段。
    # tokenize=False表示不对内容进行tokenization，
    # add_generation_prompt=True表示在内容后面添加一个生成提示 |assistant|。
    # 这些处理后的prompts将被传递给LLM进行生成。
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
