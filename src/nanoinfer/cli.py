"""Command-line interface: nano-infer "your prompt" [options]."""

import argparse

import torch

from nanoinfer.generate import generate
from nanoinfer.models.gpt2 import GPT2Model
from nanoinfer.models.qwen3 import Qwen3Model
from nanoinfer.tokenizer import GPT2Tokenizer, Qwen3Tokenizer
from nanoinfer.utils import get_device


def parse_args(argv=None):
    """Read the command-line options. argv=None means 'use the real command line'."""
    parser = argparse.ArgumentParser(
        prog="nano-infer",
        description="Generate text with GPT-2, or chat with Qwen3, on nano-infer.",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="gpt2: the text to continue. qwen3: your message (leave out to chat)",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="gpt2",
        choices=["gpt2", "qwen3"],
        help="which model to run (default: gpt2)",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="qwen3 only: let the model reason in <think> ... </think> first",
    )
    parser.add_argument(
        "-n",
        "--max-new-tokens",
        type=int,
        default=50,
        help="how many tokens to generate (default: 50)",
    )
    parser.add_argument(
        "-t",
        "--temperature",
        type=float,
        default=0.0,
        help="0 = greedy; above 0 = sampling (default: 0)",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=None,
        help="sample only from the k most likely tokens",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="sample only from the smallest set of tokens reaching probability p",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=None,
        help="random seed, for reproducible sampling",
    )
    parser.add_argument(
        "-d",
        "--device",
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="where to run (default: auto)",
    )
    args = parser.parse_args(argv)

    if args.model == "gpt2" and args.prompt is None:
        parser.error("gpt2 needs a prompt to continue")
    if args.model == "gpt2" and args.think:
        parser.error("--think only applies to qwen3")

    if args.temperature == 0 and (args.top_k is not None or args.top_p is not None):
        parser.error(
            "--top-k and --top-p only apply when sampling; set --temperature above 0"
        )
    return args


def reply(model, tok, messages, args, device):
    """Run the chat template on the whole history and return Qwen3's answer."""
    prompt = tok.apply_chat_template(messages, enable_thinking=args.think)
    idx = torch.tensor([tok.encode(prompt)], device=device)
    out = generate(
        model,
        idx,
        args.max_new_tokens,
        eos_id=tok.stop_ids,  # <|im_end|> ends the reply
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
    )
    new_tokens = out[0, idx.shape[1] :].tolist()  # only the reply, not the prompt
    return tok.decode(new_tokens, skip_special=True).strip()


def chat(model, tok, args, device):
    """Interactive chat: the whole history is sent again every turn."""
    print("Chatting with Qwen3-0.6B. Empty line or Ctrl-D to quit.")
    messages = []
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        messages.append({"role": "user", "content": text})
        answer = reply(model, tok, messages, args, device)
        print(f"qwen> {answer}")
        messages.append({"role": "assistant", "content": answer})


def main(argv=None):
    """GPT-2: continue the prompt. Qwen3: answer the prompt, or chat without one."""
    args = parse_args(argv)
    device = get_device(args.device)

    if args.model == "qwen3":
        tok = Qwen3Tokenizer()
        model = Qwen3Model.from_pretrained(dtype=torch.bfloat16).to(device)
        if args.prompt is None:
            chat(model, tok, args, device)
        else:
            messages = [{"role": "user", "content": args.prompt}]
            print(reply(model, tok, messages, args, device))
        return

    tok = GPT2Tokenizer()
    model = GPT2Model.from_pretrained().to(device)
    idx = torch.tensor([tok.encode(args.prompt)], device=device)

    out = generate(
        model,
        idx,
        args.max_new_tokens,
        eos_id=tok.eot_id,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
    )
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
