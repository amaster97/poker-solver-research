//! Temporary strategy rows and action values live until the recursive walk returns.
const INITIAL_CAPACITY_F64: usize = 1 << 17;
pub struct BumpArena {
    buf: Vec<f64>,
    mark: usize,
}

impl BumpArena {
    /// Construct an empty arena with the default 1 MB initial capacity.
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(INITIAL_CAPACITY_F64),
            mark: 0,
        }
    }

    /// Reserve `n` zeroed `f64`s; returns the offset into the arena.
    ///
    /// Grows the backing `Vec` by doubling when capacity is exhausted.
    /// The returned offset remains valid until the arena's mark is reset
    /// at or below the returned offset.
    #[inline]
    pub fn alloc_zeroed(&mut self, n: usize) -> usize {
        let start = self.mark;
        let end = start + n;
        if end > self.buf.len() {
            // Grow by doubling. Reserve at least `end`; never shrink.
            let old_len = self.buf.len();
            let new_len = end
                .max(self.buf.len().saturating_mul(2))
                .max(INITIAL_CAPACITY_F64);
            self.buf.resize(new_len, 0.0);
            // Resize zeroed the new tail. Clear the reused part as well.
            for x in &mut self.buf[start..old_len] {
                *x = 0.0;
            }
        } else {
            // The slot may hold stale data from a prior allocation that
            // hit this region. Zero it explicitly. LLVM lowers this to
            // `memset` on both aarch64 and x86_64.
            for x in &mut self.buf[start..end] {
                *x = 0.0;
            }
        }
        self.mark = end;
        start
    }

    /// Borrow an immutable slice of length `n` at offset `off`.
    #[inline]
    pub fn get(&self, off: usize, n: usize) -> &[f64] {
        &self.buf[off..off + n]
    }

    /// Borrow a mutable slice of length `n` at offset `off`.
    #[inline]
    pub fn get_mut(&mut self, off: usize, n: usize) -> &mut [f64] {
        &mut self.buf[off..off + n]
    }
    /// Current high-water-mark (number of `f64`s in use).
    #[inline]
    pub fn mark(&self) -> usize {
        self.mark
    }

    /// Reset the high-water-mark to `m`. All offsets `>= m` are invalidated.
    /// Backing capacity is retained for reuse.
    #[inline]
    pub fn reset_to(&mut self, m: usize) {
        debug_assert!(
            m <= self.mark,
            "BumpArena::reset_to: cannot advance via reset"
        );
        self.mark = m;
    }
}
