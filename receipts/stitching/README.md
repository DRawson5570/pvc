# Stitching a reference page into a conversation · December 12, 2026

**The model returned all six gate codes in one question each and all six in a two-step lookup.** This lab test used an experimental replay tool with the 23-patch PVC engine on an RTX 3080. The tool is outside the public release.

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

## What changed

An earlier direct join kept the work page’s independently computed state and recovered 3/6 codes in each lookup format. In the replay run the server reused all 16,384 reference tokens and processed the 4,096 work tokens with the reference available. Preparing the combined 20,480-cell page took **56.28 seconds**, excluding the questions. Reading the combined input continuously also recovered 6/6 in both formats.

This test covers six fixed assignments. A 300,000-token library alongside a live chat still needs separate validation.

The run used Qwen4-35B-A3B Q4_K_M (the [development file](../dev-build/README.md) with SHA-256 starting `8f8e4bd9`), a 4,096-token live window, 2,048-token chunks and a microbatch of 128.
