use core_engine::{BlockStorage, DiskSlot, EngineError};
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// Pre-allocated NVMe slab file using positional `pread`/`pwrite` (`FileExt`)
/// for deterministic, zero-mmap-bloat block I/O on macOS.
pub struct NvmeSlabStorage {
    file: File,
    path: PathBuf,
    block_size_bytes: usize,
    total_slots: u32,
    cleanup_on_drop: bool,
    pub bytes_written: u64,
    pub bytes_read: u64,
}

impl NvmeSlabStorage {
    /// Opens or creates a contiguous slab file of `total_slots * block_size_bytes`.
    pub fn open<P: AsRef<Path>>(
        path: P,
        total_slots: u32,
        block_size_bytes: usize,
        cleanup_on_drop: bool,
    ) -> io::Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path_buf)?;

        let total_bytes = (total_slots as u64) * (block_size_bytes as u64);
        file.set_len(total_bytes)?;
        file.sync_all()?;

        Ok(Self {
            file,
            path: path_buf,
            block_size_bytes,
            total_slots,
            cleanup_on_drop,
            bytes_written: 0,
            bytes_read: 0,
        })
    }

    fn slot_offset(&self, disk_slot: DiskSlot) -> Result<u64, EngineError> {
        if disk_slot >= self.total_slots {
            return Err(EngineError::StorageFault);
        }
        Ok((disk_slot as u64) * (self.block_size_bytes as u64))
    }
}

impl BlockStorage for NvmeSlabStorage {
    fn write_block(&mut self, disk_slot: DiskSlot, data: &[u8]) -> Result<(), EngineError> {
        if data.len() != self.block_size_bytes {
            return Err(EngineError::StorageFault);
        }
        let offset = self.slot_offset(disk_slot)?;
        self.file
            .write_all_at(data, offset)
            .map_err(|_| EngineError::StorageFault)?;
        self.bytes_written += data.len() as u64;
        Ok(())
    }

    fn read_block(&mut self, disk_slot: DiskSlot, buf: &mut [u8]) -> Result<(), EngineError> {
        if buf.len() != self.block_size_bytes {
            return Err(EngineError::StorageFault);
        }
        let offset = self.slot_offset(disk_slot)?;
        self.file
            .read_exact_at(buf, offset)
            .map_err(|_| EngineError::StorageFault)?;
        self.bytes_read += buf.len() as u64;
        Ok(())
    }
}

impl Drop for NvmeSlabStorage {
    fn drop(&mut self) {
        if self.cleanup_on_drop {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_engine::{AllocationOutcome, PagedKvAllocator, VirtualClock};
    use std::time::Instant;

    #[test]
    fn test_real_m1_nvme_eviction_storm() {
        // 192 KB per block (exact Qwen2.5-0.5B 16-token FP16 block size!)
        let block_size = 192 * 1024;
        let tokens_per_block = 16;

        // Tiny RAM budget: 16 blocks (~3 MB RAM) vs 512 SSD slots (~96 MB SSD)
        let mut allocator = PagedKvAllocator::new(16, 512, tokens_per_block, block_size);
        let mut ram_pool = vec![0u8; 16 * block_size];
        let mut nvme = NvmeSlabStorage::open("/tmp/flashkv_test_slab.bin", 512, block_size, true)
            .expect("Failed to open NVMe slab file");

        let mut clock = VirtualClock::default();

        // Write 100 distinct 16-token blocks (forces 84 real SSD evictions)
        let write_start = Instant::now();
        for i in 0..100u32 {
            clock.advance(1);
            let tokens: Vec<u32> = (0..16).map(|t| i * 100 + t).collect();
            let res = allocator
                .acquire_sequence(&tokens, clock.now(), &mut ram_pool, &mut nvme)
                .unwrap();

            if let AllocationOutcome::CacheMiss { block_id, ram_slot } = res.outcomes[0] {
                let off = (ram_slot as usize) * block_size;
                ram_pool[off..off + block_size].fill((i & 0xFF) as u8);
                allocator.release(block_id, clock.now()).unwrap();
            }
        }
        let write_elapsed = write_start.elapsed();

        // Reload block #0 (which was evicted to SSD early on) and verify xxhash + bytes
        clock.advance(10);
        let read_start = Instant::now();
        let first_tokens: Vec<u32> = (0..16).collect();
        let promoted = allocator
            .acquire_sequence(&first_tokens, clock.now(), &mut ram_pool, &mut nvme)
            .unwrap();
        let read_elapsed = read_start.elapsed();

        match promoted.outcomes[0] {
            AllocationOutcome::ColdHitPromoted { ram_slot, .. } => {
                let off = (ram_slot as usize) * block_size;
                assert!(ram_pool[off..off + block_size].iter().all(|&b| b == 0));
            }
            other => panic!("Expected ColdHitPromoted from NVMe, got {:?}", other),
        }

        println!(
            "Real M1 NVMe Test PASSED | Written: {:.2} MB in {:?} | Cold Block Promote (192 KB): {:?}",
            nvme.bytes_written as f64 / (1024.0 * 1024.0),
            write_elapsed,
            read_elapsed
        );
    }
}
