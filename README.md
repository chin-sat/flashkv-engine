# FlashKV: Deterministic NVMe-Tiered LLM Inference Engine in Rust

**FlashKV** is a deterministic, multi-tenant LLM inference engine built from scratch in pure Rust for constrained Apple Silicon hardware (8GB M1). Inspired by **TigerBeetle** (deterministic simulation testing & strict state-machine invariants), **SGLang** (Radix prefix caching), and **Mooncake / MFlashKV** (tiered NVMe KV-cache offloading), FlashKV decouples the paging and scheduling state machine from neural network execution.

---

## Key Highlights & Benchmarks

### 1. Real Hardware Benchmark (Apple M1 8GB — Metal GPU + Qwen2.5-0.5B-Instruct Q4_K_M)
Evaluated across 20 multi-tenant requests sharing an enterprise compliance policy prefix (~668 tokens / 41 KV blocks per request):

| Metric | Uncached Baseline | FlashKV (Radix + NVMe) | Improvement |
| :--- | :---: | :---: | :---: |
| **P50 Time-To-First-Token (TTFT)** | `95.34 ms` | **`19.02 ms`** | **5.01x faster** |
| **P99 Time-To-First-Token (TTFT)** | `119.89 ms` | **`94.25 ms`** | **1.27x faster** |
| **Radix Prefix Block Reuse** | `0 / 824` (0%) | **`760 / 824` (92.2%)** | **Zero redundant prefill** |

### 2. Deterministic Simulation Testing (`sim-harness` — 75,000 Virtual Ticks)
Stress-tested across 25 PRNG seeds (`ChaCha8Rng`) under heavy RAM contention (32 hot slots vs. 256 cold SSD slots) with **3% injected NVMe read/write faults** and controller latency jitter:

| Metric | Uncached Baseline | FlashKV Simulator | Improvement |
| :--- | :---: | :---: | :---: |
| **Average P50 TTFT** | `140.08 ms` | **`28.77 ms`** | **4.87x faster** |
| **Silent Data Corruption** | — | **`0` mismatches** | **100% `xxh3_64` verified** |
| **Leaked / Double-Allocated Blocks** | — | **`0` violations** | **Checked on every transition** |

---

## Workspace Architecture

FlashKV is structured into four isolated Rust crates so 100% of the core paging, eviction, and Radix tree logic is shared identically between the deterministic simulator and the Apple Metal runtime:

```text
flashkv-engine/
├── core-engine/    # Pure deterministic state machine (zero I/O, zero wall-clock time)
│   ├── VirtualClock       # Deterministic tick counter replacing std::time::Instant
│   ├── PrefixHasher       # Merkle-style cumulative xxh3_64 hashing for multi-block prefix trees
│   └── PagedKvAllocator   # Free -> ActiveHot -> EvictedCold state machine + invariant assertions
├── storage-nvme/   # Positional pread/pwrite (FileExt) slab storage on macOS NVMe SSD
├── sim-harness/    # Seeded multi-tenant workload generator + FaultyStorage chaos testing
└── runtime-m1/     # Hugging Face Candle (Metal GPU) + Qwen2.5-0.5B + logit-level JSON FSM masker
