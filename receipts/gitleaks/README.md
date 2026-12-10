# Secret and privacy scans of this repository

All scans ran on the repository's single commit.

**gitleaks** ([VERSION](VERSION)). Three scans, each with the repository's `.gitleaks.toml`:
- `dir .`: no leaks ([dir-scan.log](dir-scan.log), [dir-scan.json](dir-scan.json)).
- `git . --log-opts=--all`: 1 commit, no leaks ([git-scan.log](git-scan.log), [git-scan.json](git-scan.json)).
- `dir patches`: no leaks ([patches-scan.log](patches-scan.log), [patches-scan.json](patches-scan.json)).

`.gitleaks.toml` is gitleaks' default rules plus one allowlist entry, for the `tokens_sha256` fields of the measurement
receipts. It uses the single-table `[allowlist]` form, which gitleaks 8.24.3 and 8.30.1 both read; both report 0 with it. With the default rules alone, `dir .` reports 28 findings, all of them such hashes
([default-rules-findings.txt](default-rules-findings.txt)).

**Public-release rules** ([public-rules-scan.txt](public-rules-scan.txt)). The project's own regexes, run over every
tracked text file:
- private steering code: 0 lines;
- session identity: 0 lines;
- credentials: 0 lines;
- "contact address" and "operator reference": the author line, the no-reply address and the co-author line only;
- "internal IP": llama.cpp log timestamps (`10.17.757.530 I ...`) only.

**Every blob of the history.** Every blob reachable from `git rev-list --all --objects` was searched for:
- internal bug tags (`B` followed by two or three digits);
- internal file names;
- the word "production";
- host names and home or mount paths;
- private addresses;
- names of internal services and models;
- email addresses.

The only hits were these:
- the searched-for terms named in `../THIRD_REVIEW_RESPONSE.md` and in this file;
- llama.cpp's build fingerprint `b19-493a750` in two copies of one server reply in `../pvc-tests/compile-fail/`.
- three bytes that happen to read `b38` inside the compressed token stream `../speed/harness/diagnostic-200k/tokens.u32.gz`. The only email
addresses are the author's GitHub no-reply address, `noreply@anthropic.com` (co-author line, see CREDITS) and two
`example.invalid` placeholders used by `tools/materialize.sh` and the `Dockerfile` for `git am`.
