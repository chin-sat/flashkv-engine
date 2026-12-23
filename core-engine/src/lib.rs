use std::collections::{HashMap, VecDeque};
use xxhash_rust::xxh3::{xxh3_64, Xxh3};

pub type BlockId = u32;
pub type RamSlot = u32;
pub type DiskSlot = u32;
pub type Tick = u64;
pub type PrefixHash = u64;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct VirtualClock {
    now: Tick,
}

impl VirtualClock {
    pub fn advance(&mut self, ticks: Tick) {
        self.now += ticks;
    }
    pub fn now(&self) -> Tick {
        self.now
    }
}

/// Computes cumulative Merkle-style hashes over fixed-size token chunks.
/// Guarantees that block `N` only matches if blocks `0..=N` are identical.
pub struct PrefixHasher;

impl PrefixHasher {
    pub fn compute_block_hashes(tokens: &[u32], tokens_per_block: usize) -> Vec<PrefixHash> {
        let mut hashes = Vec::new();
        let mut parent_hash: u64 = 0xCBF2_9CE4_8422_2325; // Deterministic seed

        for chunk in tokens.chunks_exact(tokens_per_block) {
            let mut hasher = Xxh3::new();
            hasher.update(&parent_hash.to_le_bytes());
            for &tok in chunk {
                hasher.update(&tok.to_le_bytes());
            }
            let current_hash = hasher.digest();
            hashes.push(current_hash);
            parent_hash = current_hash;
        }
        hashes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockState {
    Free,
    ActiveHot {
        ram_slot: RamSlot,
        ref_count: u32,
        last_used: Tick,
    },
    EvictedCold {
        disk_slot: DiskSlot,
        checksum: u64,
    },
}

#[derive(Debug, Clone)]
pub struct BlockMeta {
    pub id: BlockId,
    pub state: BlockState,
    pub prefix_hash: Option<PrefixHash>,
    pub parent_id: Option<BlockId>,
    pub children: Vec<BlockId>,
}

pub trait ComputeBackend {
    fn prefill(&mut self, ram_slots: &[RamSlot], clock: &mut VirtualClock) -> Result<(), EngineError>;
    fn decode_step(&mut self, ram_slots: &[RamSlot], clock: &mut VirtualClock) -> Result<u32, EngineError>;
}

pub trait BlockStorage {
    fn write_block(&mut self, disk_slot: DiskSlot, data: &[u8]) -> Result<(), EngineError>;
    fn read_block(&mut self, disk_slot: DiskSlot, buf: &mut [u8]) -> Result<(), EngineError>;
}

#[derive(Debug, PartialEq, Eq)]
pub enum EngineError {
    OutOfMemory,
    DiskFull,
    StorageFault,
    ChecksumMismatch {
        block_id: BlockId,
        expected: u64,
        actual: u64,
    },
    InvalidBlockState(BlockId),
}
impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineError::OutOfMemory => write!(f, "Out of unified RAM KV blocks"),
            EngineError::DiskFull => write!(f, "NVMe swap slab is full"),
            EngineError::StorageFault => write!(f, "NVMe storage I/O fault"),
            EngineError::ChecksumMismatch {
                block_id,
                expected,
                actual,
            } => write!(
                f,
                "Checksum mismatch on block {}: expected {:#x}, got {:#x}",
                block_id, expected, actual
            ),
            EngineError::InvalidBlockState(id) => write!(f, "Invalid state transition on block {}", id),
        }
    }
}

impl std::error::Error for EngineError {}


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocationOutcome {
    HotHit { block_id: BlockId, ram_slot: RamSlot },
    ColdHitPromoted { block_id: BlockId, ram_slot: RamSlot },
    CacheMiss { block_id: BlockId, ram_slot: RamSlot },
}

#[derive(Debug, Clone)]
pub struct SequenceAllocation {
    pub outcomes: Vec<AllocationOutcome>,
    /// Tokens left over that didn't fill a complete `tokens_per_block` chunk.
    pub unaligned_tail_tokens: usize,
}

pub struct PagedKvAllocator {
    tokens_per_block: usize,
    block_size_bytes: usize,
    total_ram_slots: u32,
    blocks: Vec<BlockMeta>,
    free_block_ids: VecDeque<BlockId>,
    free_ram_slots: VecDeque<RamSlot>,
    free_disk_slots: VecDeque<DiskSlot>,
    /// Cumulative PrefixHash -> BlockId
    radix_tree: HashMap<PrefixHash, BlockId>,
}

impl PagedKvAllocator {
    pub fn new(
        total_ram_slots: u32,
        total_disk_slots: u32,
        tokens_per_block: usize,
        block_size_bytes: usize,
    ) -> Self {
        let max_logical_blocks = total_ram_slots + total_disk_slots;
        let mut blocks = Vec::with_capacity(max_logical_blocks as usize);
        let mut free_block_ids = VecDeque::with_capacity(max_logical_blocks as usize);

        for id in 0..max_logical_blocks {
            blocks.push(BlockMeta {
                id,
                state: BlockState::Free,
                prefix_hash: None,
                parent_id: None,
                children: Vec::new(),
            });
            free_block_ids.push_back(id);
        }

        Self {
            tokens_per_block,
            block_size_bytes,
            total_ram_slots,
            blocks,
            free_block_ids,
            free_ram_slots: (0..total_ram_slots).collect(),
            free_disk_slots: (0..total_disk_slots).collect(),
            radix_tree: HashMap::new(),
        }
    }

    /// Walks an entire prompt token slice down the Radix tree, reusing any shared
    /// prefix blocks (hot or cold) and allocating new child branches where it diverges.
    pub fn acquire_sequence<S: BlockStorage>(
        &mut self,
        tokens: &[u32],
        now: Tick,
        ram_pool: &mut [u8],
        storage: &mut S,
    ) -> Result<SequenceAllocation, EngineError> {
        let hashes = PrefixHasher::compute_block_hashes(tokens, self.tokens_per_block);
        let unaligned_tail_tokens = tokens.len() % self.tokens_per_block;
        let mut outcomes = Vec::with_capacity(hashes.len());
        let mut parent_block_id: Option<BlockId> = None;

        for prefix_hash in hashes {
            let outcome = self.acquire_node(prefix_hash, parent_block_id, now, ram_pool, storage);
            match outcome {
                Ok(alloc) => {
                    let current_id = match alloc {
                        AllocationOutcome::HotHit { block_id, .. }
                        | AllocationOutcome::ColdHitPromoted { block_id, .. }
                        | AllocationOutcome::CacheMiss { block_id, .. } => block_id,
                    };
                    parent_block_id = Some(current_id);
                    outcomes.push(alloc);
                }
                Err(e) => {
                    // Roll back already-pinned blocks from this sequence on partial OOM/fault
                    for prev in outcomes {
                        let id = match prev {
                            AllocationOutcome::HotHit { block_id, .. }
                            | AllocationOutcome::ColdHitPromoted { block_id, .. }
                            | AllocationOutcome::CacheMiss { block_id, .. } => block_id,
                        };
                        let _ = self.release(id, now);
                    }
                    return Err(e);
                }
            }
        }

        self.assert_invariants();
        Ok(SequenceAllocation {
            outcomes,
            unaligned_tail_tokens,
        })
    }

    fn acquire_node<S: BlockStorage>(
        &mut self,
        prefix_hash: PrefixHash,
        parent_id: Option<BlockId>,
        now: Tick,
        ram_pool: &mut [u8],
        storage: &mut S,
    ) -> Result<AllocationOutcome, EngineError> {
        // 1. Prefix hit in the Radix tree
        if let Some(&block_id) = self.radix_tree.get(&prefix_hash) {
            match self.blocks[block_id as usize].state {
                BlockState::ActiveHot { ram_slot, .. } => {
                    if let BlockState::ActiveHot { ref_count, last_used, .. } =
                        &mut self.blocks[block_id as usize].state
                    {
                        *ref_count += 1;
                        *last_used = now;
                    }
                    return Ok(AllocationOutcome::HotHit { block_id, ram_slot });
                }
                BlockState::EvictedCold { .. } => {
                    let ram_slot = self.promote_cold_block(block_id, now, ram_pool, storage)?;
                    return Ok(AllocationOutcome::ColdHitPromoted { block_id, ram_slot });
                }
                BlockState::Free => return Err(EngineError::InvalidBlockState(block_id)),
            }
        }

        // 2. Prefix branch miss: allocate a new tree node
        let ram_slot = match self.free_ram_slots.pop_front() {
            Some(slot) => slot,
            None => {
                self.evict_lru_block(ram_pool, storage)?;
                self.free_ram_slots.pop_front().ok_or(EngineError::OutOfMemory)?
            }
        };

        let block_id = self.free_block_ids.pop_front().ok_or(EngineError::OutOfMemory)?;
        let meta = &mut self.blocks[block_id as usize];
        meta.state = BlockState::ActiveHot {
            ram_slot,
            ref_count: 1,
            last_used: now,
        };
        meta.prefix_hash = Some(prefix_hash);
        meta.parent_id = parent_id;
        meta.children.clear();

        if let Some(pid) = parent_id {
            self.blocks[pid as usize].children.push(block_id);
        }

        self.radix_tree.insert(prefix_hash, block_id);
        Ok(AllocationOutcome::CacheMiss { block_id, ram_slot })
    }

    pub fn evict_lru_block<S: BlockStorage>(
        &mut self,
        ram_pool: &[u8],
        storage: &mut S,
    ) -> Result<BlockId, EngineError> {
        let victim = self
            .blocks
            .iter()
            .filter_map(|b| match b.state {
                BlockState::ActiveHot {
                    ram_slot,
                    ref_count: 0,
                    last_used,
                } => Some((b.id, ram_slot, last_used)),
                _ => None,
            })
            .min_by_key(|&(_, _, last_used)| last_used);

        let (victim_id, ram_slot, _) = victim.ok_or(EngineError::OutOfMemory)?;
        let disk_slot = self.free_disk_slots.pop_front().ok_or(EngineError::DiskFull)?;

        let offset = (ram_slot as usize) * self.block_size_bytes;
        let block_bytes = &ram_pool[offset..offset + self.block_size_bytes];
        let checksum = xxh3_64(block_bytes);

        if let Err(e) = storage.write_block(disk_slot, block_bytes) {
            self.free_disk_slots.push_front(disk_slot);
            return Err(e);
        }

        self.blocks[victim_id as usize].state = BlockState::EvictedCold { disk_slot, checksum };
        self.free_ram_slots.push_back(ram_slot);

        self.assert_invariants();
        Ok(victim_id)
    }

    pub fn promote_cold_block<S: BlockStorage>(
        &mut self,
        block_id: BlockId,
        now: Tick,
        ram_pool: &mut [u8],
        storage: &mut S,
    ) -> Result<RamSlot, EngineError> {
        let (disk_slot, expected_checksum) = match self.blocks[block_id as usize].state {
            BlockState::EvictedCold { disk_slot, checksum } => (disk_slot, checksum),
            _ => return Err(EngineError::InvalidBlockState(block_id)),
        };

        let ram_slot = match self.free_ram_slots.pop_front() {
            Some(slot) => slot,
            None => {
                self.evict_lru_block(ram_pool, storage)?;
                self.free_ram_slots.pop_front().ok_or(EngineError::OutOfMemory)?
            }
        };

        let offset = (ram_slot as usize) * self.block_size_bytes;
        let target_slice = &mut ram_pool[offset..offset + self.block_size_bytes];

        if let Err(e) = storage.read_block(disk_slot, target_slice) {
            self.free_ram_slots.push_front(ram_slot);
            return Err(e);
        }

        let actual_checksum = xxh3_64(target_slice);
        if actual_checksum != expected_checksum {
            self.free_ram_slots.push_front(ram_slot);
            return Err(EngineError::ChecksumMismatch {
                block_id,
                expected: expected_checksum,
                actual: actual_checksum,
            });
        }

        self.blocks[block_id as usize].state = BlockState::ActiveHot {
            ram_slot,
            ref_count: 1,
            last_used: now,
        };
        self.free_disk_slots.push_back(disk_slot);

        self.assert_invariants();
        Ok(ram_slot)
    }

    pub fn release(&mut self, block_id: BlockId, now: Tick) -> Result<(), EngineError> {
        match &mut self.blocks[block_id as usize].state {
            BlockState::ActiveHot {
                ref_count,
                last_used,
                ..
            } => {
                if *ref_count == 0 {
                    return Err(EngineError::InvalidBlockState(block_id));
                }
                *ref_count -= 1;
                *last_used = now;
                self.assert_invariants();
                Ok(())
            }
            _ => Err(EngineError::InvalidBlockState(block_id)),
        }
    }

    /// Releases an entire sequence of allocated blocks at once.
    pub fn release_sequence(&mut self, alloc: &SequenceAllocation, now: Tick) -> Result<(), EngineError> {
        for item in &alloc.outcomes {
            let block_id = match *item {
                AllocationOutcome::HotHit { block_id, .. }
                | AllocationOutcome::ColdHitPromoted { block_id, .. }
                | AllocationOutcome::CacheMiss { block_id, .. } => block_id,
            };
            self.release(block_id, now)?;
        }
        Ok(())
    }

    pub fn assert_invariants(&self) {
        let mut hot_count = 0;
        let mut cold_count = 0;
        let mut free_count = 0;

        for b in &self.blocks {
            match b.state {
                BlockState::Free => free_count += 1,
                BlockState::ActiveHot { .. } => hot_count += 1,
                BlockState::EvictedCold { .. } => cold_count += 1,
            }

            // Invariant 4: Every child points back to this block as its parent
            for &child_id in &b.children {
                assert_eq!(
                    self.blocks[child_id as usize].parent_id,
                    Some(b.id),
                    "Radix tree parent-child link corrupted"
                );
            }
        }

        assert_eq!(
            hot_count + self.free_ram_slots.len(),
            self.total_ram_slots as usize,
            "RAM slot conservation violated"
        );
        assert_eq!(
            hot_count + cold_count + free_count,
            self.blocks.len(),
            "Total block conservation violated"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockDisk {
        slots: HashMap<DiskSlot, Vec<u8>>,
    }

    impl BlockStorage for MockDisk {
        fn write_block(&mut self, disk_slot: DiskSlot, data: &[u8]) -> Result<(), EngineError> {
            self.slots.insert(disk_slot, data.to_vec());
            Ok(())
        }
        fn read_block(&mut self, disk_slot: DiskSlot, buf: &mut [u8]) -> Result<(), EngineError> {
            let stored = self.slots.get(&disk_slot).ok_or(EngineError::StorageFault)?;
            buf.copy_from_slice(stored);
            Ok(())
        }
    }

    #[test]
    fn test_partial_prefix_match_across_tenants() {
        let tokens_per_block = 4;
        let block_size = 64;
        let mut alloc = PagedKvAllocator::new(10, 10, tokens_per_block, block_size);
        let mut ram_pool = vec![0u8; 10 * block_size];
        let mut disk = MockDisk { slots: HashMap::new() };
        let mut clock = VirtualClock::default();

        // Tenant A sends 12 tokens (3 blocks): [System(8 tokens)] + [QueryA(4 tokens)]
        let tenant_a_tokens = vec![1, 2, 3, 4, 5, 6, 7, 8, 100, 101, 102, 103];
        let res_a = alloc
            .acquire_sequence(&tenant_a_tokens, clock.now(), &mut ram_pool, &mut disk)
            .unwrap();
        assert_eq!(res_a.outcomes.len(), 3);
        assert!(res_a.outcomes.iter().all(|o| matches!(o, AllocationOutcome::CacheMiss { .. })));

        clock.advance(5);

        // Tenant B sends 14 tokens (3 full blocks + 2 tail tokens):
        // Shares the first 8 tokens (2 blocks) with Tenant A, diverges on block 3!
        let tenant_b_tokens = vec![1, 2, 3, 4, 5, 6, 7, 8, 200, 201, 202, 203, 999, 998];
        let res_b = alloc
            .acquire_sequence(&tenant_b_tokens, clock.now(), &mut ram_pool, &mut disk)
            .unwrap();

        assert_eq!(res_b.outcomes.len(), 3);
        assert_eq!(res_b.unaligned_tail_tokens, 2);
        assert!(matches!(res_b.outcomes[0], AllocationOutcome::HotHit { .. }));
        assert!(matches!(res_b.outcomes[1], AllocationOutcome::HotHit { .. }));
        assert!(matches!(res_b.outcomes[2], AllocationOutcome::CacheMiss { .. }));

        alloc.release_sequence(&res_a, clock.now()).unwrap();
        alloc.release_sequence(&res_b, clock.now()).unwrap();
    }
}
