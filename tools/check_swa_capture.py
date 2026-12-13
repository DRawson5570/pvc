#!/usr/bin/env python3
"""Run cold restart and append checks with small synthetic GPT-OSS weights."""
import argparse
from pathlib import Path
import tempfile

import gguf
import numpy as np

from check_pvc_boundary import exercise


def make_fixture(path):
    """Create four alternating attention layers and two KV heads. No trained weights."""
    writer = gguf.GGUFWriter(str(path), "gpt-oss")
    writer.add_name("PVC sliding window test")
    writer.add_context_length(2048)
    writer.add_embedding_length(256)
    writer.add_block_count(4)
    writer.add_feed_forward_length(256)
    writer.add_head_count(4)
    writer.add_head_count_kv(2)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_expert_count(4)
    writer.add_expert_used_count(2)
    writer.add_expert_feed_forward_length(256)
    writer.add_sliding_window(64)
    writer.add_tokenizer_model("llama")
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
    writer.add_token_list(tokens + [f"row{i}" for i in range(253)])
    writer.add_token_scores([0.0] * 512)
    writer.add_token_types([2, 3, 3] + [6] * 256 + [1] * 253)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    rng = np.random.default_rng(23)

    def add(name, *shape, bias=False):
        values = np.ones(shape) if "norm" in name else rng.standard_normal(shape) * 0.03
        writer.add_tensor(name + (".bias" if bias else ".weight"), values.astype(np.float32))

    add("token_embd", 512, 256)
    add("output", 512, 256)
    add("output_norm", 256)
    for i in range(4):
        prefix = f"blk.{i}."
        add(prefix + "attn_norm", 256)
        add(prefix + "post_attention_norm", 256)
        add(prefix + "attn_sinks", 4)
        for key, n in (("attn_q", 256), ("attn_k", 128), ("attn_v", 128),
                       ("attn_output", 256), ("ffn_gate_inp", 4)):
            add(prefix + key, n, 256)
            add(prefix + key, n, bias=True)
        for key in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            add(prefix + key, 4, 256, 256)
            add(prefix + key, 4, 256, bias=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    args = parser.parse_args()
    args.swa_full = True
    with tempfile.TemporaryDirectory(prefix="pvc-swa-") as temp:
        args.model = Path(temp) / "synthetic.gguf"
        make_fixture(args.model)
        for args.host_store in (False, True):
            folder = Path(temp) / ("host" if args.host_store else "default")
            folder.mkdir()
            exercise(args, folder)


if __name__ == "__main__":
    main()
