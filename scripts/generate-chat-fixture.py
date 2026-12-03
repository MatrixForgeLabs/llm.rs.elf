#!/usr/bin/env python3
"""Write a tiny ZAPPM model that greedily replies OK and then emits EOS."""

import argparse
import struct
from pathlib import Path

HIDDEN, FFN, VOCAB = 32, 64, 264
PIECES = [b"<s>", b"</s>", b"<|im_start|>", b"<|im_end|>", b"<think>", b"</think>", b"OK", b""] + [
    bytes([byte]) for byte in range(256)
]


def generate(path):
    def tensor(rows, cols, *, first=None, fill=0):
        result = bytearray(struct.pack("<f", fill) * (rows * cols))
        for row, value in (first or {}).items():
            struct.pack_into("<f", result, row * cols * 4, value)
        return result

    tensors = [
        tensor(VOCAB, HIDDEN, first={i: -1 if i == 6 else 1 for i in range(VOCAB)}),
        tensor(1, HIDDEN, fill=1), tensor(VOCAB, HIDDEN, first={1: -1, 6: 1}),
        tensor(1, HIDDEN, fill=1), tensor(HIDDEN, HIDDEN), tensor(16, HIDDEN),
        tensor(16, HIDDEN), tensor(HIDDEN, HIDDEN), tensor(1, HIDDEN, fill=1),
        tensor(FFN, HIDDEN), tensor(FFN, HIDDEN), tensor(HIDDEN, FFN),
    ]
    directory = 4096
    byte_map = directory + 16 * len(tensors)
    offsets = byte_map + 4 * 256
    lengths = offsets + 4 * VOCAB
    pool_offset = lengths + 2 * VOCAB
    pool = b"".join(PIECES)
    merge_offset = pool_offset + len(pool)
    image = bytearray(merge_offset + 16)
    struct.pack_into("<256I", image, byte_map, *range(8, 264))
    cursor = 0
    for token, piece in enumerate(PIECES):
        struct.pack_into("<I", image, offsets + 4 * token, cursor)
        struct.pack_into("<H", image, lengths + 2 * token, len(piece))
        cursor += len(piece)
    image[pool_offset:merge_offset] = pool
    struct.pack_into("<IIII", image, merge_offset, 0, 0, 0, 0xffffffff)
    for i, data in enumerate(tensors):
        image.extend(bytes((-len(image)) % 64))
        struct.pack_into("<QII", image, directory + i * 16, len(image), 0, len(data))
        image.extend(data)
    struct.pack_into(
        "<8s8I2f8I8QI", image, 0, b"ZAPP5M01", HIDDEN, 1, FFN, 4, 2, 8,
        VOCAB, len(tensors), 1e-5, 10000, 0, 1, 2, 3, 4, 5, 0, 1,
        directory, byte_map, offsets, lengths, pool_offset, len(pool), merge_offset,
        len(image), 0,
    )
    path.write_bytes(image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
