use core_engine::{
    AllocationOutcome, BlockStorage, DiskSlot, EngineError, PagedKvAllocator, SequenceAllocation,
    VirtualClock,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, VecDeque};
use std::env;

/// Deterministic NVMe storage simulator with realistic M1 SSD latency jitter + fault injection.
struct FaultyStorage {
    rng: ChaCha8Rng,
    slots: HashMap<DiskSlot, Vec<u8>>,
    fault_probability: f64,
    pub reads: u64,
    pub writes: u64,
    pub injected_faults: u64,
    pub last_op_latency_us: u64,
}

impl FaultyStorage {
    fn new(seed: u64, fault_probability: f64) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
            slots: HashMap::new(),
            fault_probability,
            reads: 0,
            writes: 0,
            injected_faults: 0,
            last_op_latency_us: 0,
        }
    }

    fn sample_nvme_latency_us(&mut self) -> u64 {
        // 95% fast M1 NVMe read/write (300us - 1,200us), 5% controller queue jitter spike (5ms - 25ms)
        if self.rng.gen_bool(0.05) {
            self.rng.gen_range(5_000..=25_000)
        } else {
            self.rng.gen_range(300..=1_200)
        }
    }
}

impl BlockStorage for FaultyStorage {
    fn write_block(&mut self, disk_slot: DiskSlot, data: &[u8]) -> Result<(), EngineError> {
        self.last_op_latency_us = self.sample_nvme_latency_us();
        if self.rng.gen_bool(self.fault_probability) {
            self.injected_faults += 1;
            return Err(EngineError::StorageFault);
        }
        self.writes += 1;
        self.slots.insert(disk_slot, data.to_vec());
        Ok(())
    }

    fn read_block(&mut self, disk_slot: DiskSlot, buf: &mut [u8]) -> Result<(), EngineError> {
        self.last_op_latency_us = self.sample_nvme_latency_us();
        if self.rng.gen_bool(self.fault_probability) {
            self.injected_faults += 1;
            return Err(EngineError::StorageFault);
        }
        let stored = self.slots.get(&disk_slot).ok_or(EngineError::StorageFault)?;
        self.reads += 1;
        buf.copy_from_slice(stored);
        Ok(())
    }
}

struct InFlightRequest {
    release_at: u64,
    allocation: SequenceAllocation,
}

#[derive(Default)]
struct SimMetrics {
    hot_hits: u64,
    cold_hits: u64,
    misses: u64,
    shed_requests: u64,
    /// Per-request TTFT in microseconds for our Radix + NVMe engine
    tiered_ttft_us: Vec<u64>,
    /// Per-request TTFT in microseconds if every block had to be recomputed from scratch
    uncached_baseline_ttft_us: Vec<u64>,
}

impl SimMetrics {
    fn percentile(sorted: &[u64], pct: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let idx = ((sorted.len() - 1) as f64 * pct).round() as usize;
        sorted[idx] as f64 / 1000.0 // Convert microseconds -> milliseconds
    }

    fn summary(&mut self) -> (f64, f64, f64, f64) {
        self.tiered_ttft_us.sort_unstable();
        self.uncached_baseline_ttft_us.sort_unstable();

        let tiered_p50 = Self::percentile(&self.tiered_ttft_us, 0.50);
        let tiered_p99 = Self::percentile(&self.tiered_ttft_us, 0.99);
        let base_p50 = Self::percentile(&self.uncached_baseline_ttft_us, 0.50);
        let base_p99 = Self::percentile(&self.uncached_baseline_ttft_us, 0.99);
        (tiered_p50, tiered_p99, base_p50, base_p99)
    }
}

fn run_simulation(seed: u64, total_ticks: u64, fault_prob: f64) -> SimMetrics {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let block_size = 64;
    let tokens_per_block = 4;

    // Tight RAM (32 blocks) vs SSD (256 blocks) to force frequent eviction/promotion cycles
    let mut allocator = PagedKvAllocator::new(32, 256, tokens_per_block, block_size);
    let mut ram_pool = vec![0u8; 32 * block_size];
    let mut storage = FaultyStorage::new(seed ^ 0x5555_AAAA, fault_prob);
    let mut clock = VirtualClock::default();
    let mut metrics = SimMetrics::default();

    // 5 shared enterprise policy documents (each 32 tokens = 8 blocks)
    let shared_docs: Vec<Vec<u32>> = (0..5)
        .map(|doc_id| (0..32).map(|i| (doc_id + 1) * 10_000 + i).collect())
        .collect();

    let mut in_flight: VecDeque<InFlightRequest> = VecDeque::new();

    for _ in 0..total_ticks {
        clock.advance(1);
        let now = clock.now();

        // 1. Drain completed requests and unpin their KV blocks
        while let Some(front) = in_flight.front() {
            if front.release_at <= now {
                let done = in_flight.pop_front().unwrap();
                allocator.release_sequence(&done.allocation, now).unwrap();
            } else {
                break;
            }
        }

        // 2. Spawn 1-2 multi-tenant requests per tick (Zipfian-like skew toward Docs 0 & 1)
        let arrivals = rng.gen_range(1..=2);
        for _ in 0..arrivals {
            let doc_idx = match rng.gen_range(0..100) {
                0..=49 => 0,
                50..=79 => 1,
                80..=89 => 2,
                90..=94 => 3,
                _ => 4,
            };

            let mut prompt = shared_docs[doc_idx].clone();
            // Append 8 unique tenant query tokens (2 blocks)
            for _ in 0..8 {
                prompt.push(rng.gen_range(1_000_000..9_000_000));
            }

            let num_blocks = (prompt.len() / tokens_per_block) as u64;
            let prefill_cost_per_block_us: u64 = rng.gen_range(12_000..=16_000); // ~14ms GPU prefill/block

            match allocator.acquire_sequence(&prompt, now, &mut ram_pool, &mut storage) {
                Ok(alloc) => {
                    let mut request_ttft_us: u64 = 0;

                    for outcome in &alloc.outcomes {
                        match outcome {
                            AllocationOutcome::HotHit { .. } => {
                                metrics.hot_hits += 1;
                                request_ttft_us += 50; // 0.05ms RAM pointer lookup
                            }
                            AllocationOutcome::ColdHitPromoted { .. } => {
                                metrics.cold_hits += 1;
                                // NVMe read latency + minor PCIe/Unified memory copy overhead
                                request_ttft_us += storage.last_op_latency_us + 150;
                            }
                            AllocationOutcome::CacheMiss { ram_slot, .. } => {
                                metrics.misses += 1;
                                request_ttft_us += prefill_cost_per_block_us;

                                // Write deterministic stamp for xxhash roundtrip verification
                                let off = (*ram_slot as usize) * block_size;
                                let stamp = (now as u8).wrapping_add(*ram_slot as u8);
                                ram_pool[off..off + block_size].fill(stamp);
                            }
                        }
                    }

                    metrics.tiered_ttft_us.push(request_ttft_us);
                    metrics
                        .uncached_baseline_ttft_us
                        .push(num_blocks * prefill_cost_per_block_us);

                    let duration = rng.gen_range(3..=12);
                    in_flight.push_back(InFlightRequest {
                        release_at: now + duration,
                        allocation: alloc,
                    });
                }
                Err(EngineError::OutOfMemory | EngineError::DiskFull | EngineError::StorageFault) => {
                    metrics.shed_requests += 1;
                }
                Err(e) => panic!("Fatal invariant or checksum failure on seed {}: {:?}", seed, e),
            }
        }
    }

    // Drain remaining requests at shutdown
    let end_tick = clock.now() + 100;
    while let Some(done) = in_flight.pop_front() {
        allocator.release_sequence(&done.allocation, end_tick).unwrap();
    }

    metrics
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let single_seed = args
        .windows(2)
        .find(|w| w[0] == "--seed")
        .and_then(|w| w[1].parse::<u64>().ok());

    let seeds: Vec<u64> = match single_seed {
        Some(s) => vec![s],
        None => (1..=25).collect(),
    };

    println!(
        "{:<6} | {:<9} | {:<9} | {:<9} | {:<14} | {:<14} | {:<7}",
        "Seed", "HotHits", "ColdProm", "Misses", "Tiered P50/P99", "Uncached P50/99", "Speedup"
    );
    println!("{}", "-".repeat(86));

    let mut total_tiered_p50 = 0.0;
    let mut total_base_p50 = 0.0;

    for &seed in &seeds {
        let mut m = run_simulation(seed, 3_000, 0.03); // 3,000 ticks, 3% NVMe fault rate
        let (t_p50, t_p99, b_p50, b_p99) = m.summary();
        let speedup = if t_p50 > 0.0 { b_p50 / t_p50 } else { 0.0 };

        total_tiered_p50 += t_p50;
        total_base_p50 += b_p50;

        println!(
            "{:<6} | {:<9} | {:<9} | {:<9} | {:>5.1} / {:>5.1} ms | {:>6.1} / {:>5.1} ms | {:>5.2}x",
            seed, m.hot_hits, m.cold_hits, m.misses, t_p50, t_p99, b_p50, b_p99, speedup
        );
    }

    let n = seeds.len() as f64;
    println!("{}", "-".repeat(86));
    println!(
        "AVG P50 TTFT: {:.2} ms (Tiered Radix+NVMe) vs {:.2} ms (Uncached Baseline) -> {:.2}x faster",
        total_tiered_p50 / n,
        total_base_p50 / n,
        total_base_p50 / total_tiered_p50
    );
}
