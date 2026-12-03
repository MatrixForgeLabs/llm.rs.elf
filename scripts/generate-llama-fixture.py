#!/usr/bin/env python3
"""Regenerate the deterministic ZAPPM fixture and Transformers oracle."""

import argparse
import random
import struct
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

HIDDEN, FFN, HEADS, KV_HEADS, HEAD_DIM, LAYERS, VOCAB = 32, 64, 4, 2, 8, 2, 17
EPSILON, THETA = 1e-5, 10000
KV_WIDTH = KV_HEADS * HEAD_DIM
PROMPT = [1, 3, 6]
GENERATED = 3


def fixture(out):
    torch.set_num_threads(1)
    randomizer = random.Random(14760)
    config = LlamaConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=FFN,
        num_hidden_layers=LAYERS, num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS, rms_norm_eps=EPSILON, rope_theta=THETA,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    oracle = LlamaForCausalLM(config).eval()
    tensors = []

    def add(parameter, quantized=False, rope_heads=None, norm=False):
        rows, cols = (1, *parameter.shape) if norm else parameter.shape
        count = rows * cols
        if norm:
            weights = [1 + randomizer.randint(-8, 8) / 64 for _ in range(count)]
        else:
            codes = [randomizer.randint(-16, 16) for _ in range(count)]
            weights = [code / 64 for code in codes]
        if quantized:
            raw = b"".join(
                struct.pack("<e32b", 1 / 64, *codes[i:i + 32])
                for i in range(0, count, 32)
            )
        else:
            raw = struct.pack(f"<{count}f", *weights)
        tensors.append((3 if quantized else 0, raw))
        weights = torch.tensor(weights, dtype=torch.float32)
        if rope_heads is not None:
            # ZAPPM pairs neighboring channels. HF pairs the two head halves.
            weights = weights.view(rope_heads, HEAD_DIM // 2, 2, cols).transpose(1, 2)
        parameter.copy_(weights.reshape(parameter.shape))

    with torch.inference_mode():
        add(oracle.model.embed_tokens.weight, quantized=True)
        add(oracle.model.norm.weight, norm=True)
        add(oracle.lm_head.weight, quantized=True)
        for layer in oracle.model.layers:
            add(layer.input_layernorm.weight, norm=True)
            add(layer.self_attn.q_proj.weight, quantized=True, rope_heads=HEADS)
            add(layer.self_attn.k_proj.weight, rope_heads=KV_HEADS)
            add(layer.self_attn.v_proj.weight, quantized=True)
            add(layer.self_attn.o_proj.weight, quantized=True)
            add(layer.post_attention_layernorm.weight, norm=True)
            add(layer.mlp.gate_proj.weight, quantized=True)
            add(layer.mlp.up_proj.weight)
            add(layer.mlp.down_proj.weight, quantized=True)

    directory = 4096
    byte_to_token = directory + 16 * len(tensors)
    vocab_offsets = byte_to_token + 1024
    vocab_lengths = vocab_offsets + 4 * VOCAB
    vocab_pool = vocab_lengths + 2 * VOCAB
    # Empty token text and merge table. The fixture uses explicit token IDs.
    img = bytearray(vocab_pool)
    for i, (dtype, raw) in enumerate(tensors):
        img.extend(bytes((-len(img)) % 64))
        struct.pack_into("<QII", img, directory + i * 16, len(img), dtype, len(raw))
        img.extend(raw)
    struct.pack_into(
        "<8s8I2f8I8QI", img, 0, b"ZAPP5M01", HIDDEN, LAYERS, FFN, HEADS, KV_HEADS,
        HEAD_DIM, VOCAB, len(tensors), EPSILON, THETA, 0, 1, 0, 0, 0, 0, 0, 0,
        directory, byte_to_token, vocab_offsets, vocab_lengths, vocab_pool, 0,
        vocab_pool, len(img), 0,
    )
    (out / "tiny-llama.zappm").write_bytes(img)

    def record(_module, _args, result):
        layer_outputs.append(result.detach())

    handles = [layer.register_forward_hook(record) for layer in oracle.model.layers]
    tokens = list(PROMPT)
    records = []
    with torch.inference_mode():
        for i in range(len(PROMPT) + GENERATED):
            layer_outputs = []
            logits = oracle(torch.tensor([tokens[:i + 1]]), use_cache=False).logits[0, -1]
            next_id = int(logits.argmax())
            if i + 1 >= len(PROMPT) and i + 1 < len(PROMPT) + GENERATED:
                tokens.append(next_id)
            values = [*map(float, logits)]
            for hidden in layer_outputs:
                values.extend(map(float, hidden[0, -1]))
            records.append("\t".join([
                str(tokens[i]), str(next_id), *(f"{x:.9g}" for x in values),
            ]))
    for handle in handles:
        handle.remove()
    (out / "tiny-llama.tsv").write_text("\n".join(records) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    fixture(parser.parse_args().output)
