"""Generation backends. Every backend exposes generate(system, convs, prefill) -> list[str]."""
from __future__ import annotations

import os
import time


def build_messages(system: str, conv: list[dict], prefill: str = "", merge_system: bool = False) -> list[dict]:
    msgs = [dict(m) for m in conv]
    if system:
        if merge_system:  # for chat templates without a system role
            msgs[0] = {"role": "user", "content": system + "\n\n" + msgs[0]["content"]}
        else:
            msgs = [{"role": "system", "content": system}] + msgs
    if prefill:
        msgs.append({"role": "assistant", "content": prefill})
    return msgs


class VLLMBackend:
    """Local inference with vLLM (recommended on Kaggle 2xT4). Shared system prompt is
    reused through prefix caching, which makes the ~6.5k-token prompt cheap."""
    supports_prefill = True

    def __init__(self, model, tp=1, dtype="half", max_model_len=16384, max_tokens=2048,
                 temperature=1.0, quantization=None, gpu_memory_utilization=0.90,
                 merge_system=False, seed=0):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=model, tensor_parallel_size=tp, dtype=dtype,
                       max_model_len=max_model_len, quantization=quantization,
                       gpu_memory_utilization=gpu_memory_utilization,
                       enable_prefix_caching=True, seed=seed)
        self.params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
        self.merge_system = merge_system

    def generate(self, system, convs, prefill=""):
        batch = [build_messages(system, c, prefill, self.merge_system) for c in convs]
        outs = self.llm.chat(batch, self.params, add_generation_prompt=not prefill,
                             continue_final_message=bool(prefill), use_tqdm=True)
        return [o.outputs[0].text for o in outs]


class HFBackend:
    """Fallback with plain transformers (slower). Use when vLLM does not install/run."""
    supports_prefill = True

    def __init__(self, model, max_tokens=2048, temperature=1.0, batch_size=4,
                 load_in_4bit=False, merge_system=False, seed=0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
        set_seed(seed)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        qc = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
              if load_in_4bit else None)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.float16, device_map="auto", quantization_config=qc).eval()
        self.max_tokens, self.temperature = max_tokens, temperature
        self.batch_size, self.merge_system = batch_size, merge_system

    def generate(self, system, convs, prefill=""):
        texts = [self.tok.apply_chat_template(
            build_messages(system, c, prefill, self.merge_system), tokenize=False,
            add_generation_prompt=not prefill, continue_final_message=bool(prefill)) for c in convs]
        outs = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tok(texts[i:i + self.batch_size], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            with self.torch.no_grad():
                gen = self.model.generate(
                    **enc, max_new_tokens=self.max_tokens, do_sample=self.temperature > 0,
                    temperature=self.temperature if self.temperature > 0 else None,
                    top_p=1.0, pad_token_id=self.tok.pad_token_id)
            outs += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"[hf] {min(i + self.batch_size, len(texts))}/{len(texts)}", flush=True)
        return outs


class OpenAICompatBackend:
    """Any OpenAI-compatible endpoint (Gemini, Groq, OpenRouter...). No prefill support.
    Sequential with a requests-per-minute cap; finished records are saved, so a run that
    stops on a daily quota can simply be re-run later."""
    supports_prefill = False

    def __init__(self, model, base_url, api_key_env, max_tokens=2048, temperature=1.0,
                 rpm=10, max_retries=8, merge_system=False):
        from openai import OpenAI
        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"Missing environment variable {api_key_env}")
        self.client = OpenAI(base_url=base_url, api_key=key)
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        self.min_interval = 60.0 / rpm if rpm else 0.0
        self.max_retries, self.merge_system = max_retries, merge_system
        self._last = 0.0

    def _call(self, messages):
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages,
                    temperature=self.temperature, max_tokens=self.max_tokens)
                return r.choices[0].message.content or ""
            except Exception as e:  # rate limit or transient error
                delay = min(90, 2 ** (attempt + 1))
                print(f"[api] {type(e).__name__}: {str(e)[:160]} -> retry in {delay}s", flush=True)
                time.sleep(delay)
        raise RuntimeError("API kept failing (quota exhausted?). Re-run later; saved records are kept.")

    def generate(self, system, convs, prefill=""):
        return [self._call(build_messages(system, c, "", self.merge_system)) for c in convs]


PRESET_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}


def make_backend(args):
    if args.backend == "vllm":
        return VLLMBackend(args.model, tp=args.tp, dtype=args.dtype, max_model_len=args.max_model_len,
                           max_tokens=args.max_tokens, temperature=args.temperature,
                           quantization=args.quantization, gpu_memory_utilization=args.gpu_mem,
                           merge_system=args.merge_system, seed=args.seed)
    if args.backend == "hf":
        return HFBackend(args.model, max_tokens=args.max_tokens, temperature=args.temperature,
                         batch_size=args.batch_size, load_in_4bit=args.load_in_4bit,
                         merge_system=args.merge_system, seed=args.seed)
    if args.backend == "api":
        base = PRESET_URLS.get(args.base_url, args.base_url)
        return OpenAICompatBackend(args.model, base, args.api_key_env, max_tokens=args.max_tokens,
                                   temperature=args.temperature, rpm=args.rpm,
                                   merge_system=args.merge_system)
    raise ValueError(args.backend)


def add_backend_args(p):
    p.add_argument("--backend", choices=["vllm", "hf", "api"], required=True)
    p.add_argument("--model", required=True, help="HF model id or API model name")
    p.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size (2 on Kaggle 2xT4)")
    p.add_argument("--dtype", default="half", help="T4/P100 have no bf16 -> half")
    p.add_argument("--quantization", default=None, help="e.g. awq for *-AWQ checkpoints")
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=4, help="hf backend only")
    p.add_argument("--load-in-4bit", action="store_true", help="hf backend only")
    p.add_argument("--merge-system", action="store_true", help="put system prompt into 1st user turn")
    p.add_argument("--base-url", default="gemini", help="api backend: gemini|groq|openrouter|<url>")
    p.add_argument("--api-key-env", default="GEMINI_API_KEY")
    p.add_argument("--rpm", type=float, default=8, help="api backend: max requests per minute")
    p.add_argument("--seed", type=int, default=0)
