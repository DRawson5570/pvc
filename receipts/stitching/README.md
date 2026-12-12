# Stitching a reference page into a conversation · December 12, 2026

**The model returned all six gate codes in one question each and all six in a two-step lookup.** We ran the original prototype and then repeated the test through the [public library CLI](../../docs/LIBRARY.md) on an RTX 3080 with the 23-patch engine.

One page mapped sites to synthetic gate codes. Another assigned work orders to sites. For each work order we asked for the site and code together, then tested a separate two-step lookup by asking for the site first and using the answer to ask for its code. The [saved replies and timing](results.json) include the direct checks of sites and codes.

| Work order | Assigned site | Expected code | One question | Two steps |
|---|---|---|---|---|
| Juniper | Halvorsen kiln yard | `U23-9NNR` | `U23-9NNR` | `U23-9NNR` |
| Alder | Merrow salt depot | `ABL-PXWH` | `ABL-PXWH` | `ABL-PXWH` |
| Sorrel | Corwen ferry shed | `BXD-C2S6` | `BXD-C2S6` | `BXD-C2S6` |
| Hazel | Brackett rope works | `JCR-Y45W` | `JCR-Y45W` | `JCR-Y45W` |
| Wren | Ilsley grain annex | `BYY-B7UF` | `BYY-B7UF` | `BYY-B7UF` |
| Teasel | Tansy ridge pumphouse | `RMQ-KSD9` | `RMQ-KSD9` | `RMQ-KSD9` |

The table shows the returned code fields. Wren’s one-question answer gave both fields correctly before the extra commentary cut off.

## Public CLI verification

Using the same two source pages, the CLI reused 16,384 reference tokens, processed 4,096 work tokens and verified the 20,480-cell output in **60.06 seconds**. This includes staging, server processing and validation. The two source pages and their four companion files retained their SHA-256 hashes.

We unloaded the result (zero resident cells), reloaded it (20,480 cells), and repeated all 24 questions. The model gave the expected site, direct code, single-question code and two-step code for all six orders. After a server restart, we repeated the full test. All 24 answer strings matched the first run byte for byte. [Read the CLI answers](cli.json).

A separate short test used the same reference and just 16 work tokens. Stitching took **1.45 seconds**. The model gave the right site and code for Juniper, then added an unreliable source quotation. We scored only the requested fields. Several longer explanations in the main test also ran into the answer limit.

**Wording mattered in a separate check on that short work order.** “For work order Juniper, give the site and its gate code.” returned both fields correctly. Adding “Reply with just the site and code.” made the model deny that the document contained the record. We repeated both questions on two independently stitched snapshots. The pages and both companion files matched byte for byte, and each wording produced the same answer both times. The [paired replies and file hashes](cli.json) are under `short_work_wording_check`. The six-order scores above use the original questions on the 4,096-token work page.

## Prototype comparison

An earlier direct join kept the work page’s independently computed state and recovered 3/6 codes in each lookup format. In the replay run the server reused all 16,384 reference tokens and processed the 4,096 work tokens with the reference available. Preparing the combined 20,480-cell page took **56.28 seconds**, excluding the questions. Reading the combined input continuously also recovered 6/6 in both formats.

This test covers six fixed assignments. A 300,000-token library alongside a live chat still needs separate validation.

The run used Qwen4-35B-A3B Q4_K_M (the [development file](../dev-build/README.md) with SHA-256 starting `8f8e4bd9`), a 4,096-token live window, 2,048-token chunks and a microbatch of 128.
