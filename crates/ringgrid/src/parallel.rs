//! Ordered data parallelism behind the `parallel` cargo feature.

/// `f` over `items`, results in input order: on rayon's global thread pool
/// with the `parallel` feature, sequentially without.
///
/// Every call must be independent of the others (reading only shared inputs),
/// so both builds return bit-identical results; anything folded over the
/// results is folded afterwards, in input order. Calls may nest: an inner
/// `map_ordered` inside `f` shares the same pool through rayon's
/// work-stealing.
pub(crate) fn map_ordered<T: Sync, R: Send>(
    items: &[T],
    f: impl Fn(&T) -> R + Sync + Send,
) -> Vec<R> {
    #[cfg(feature = "parallel")]
    {
        use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
        items.par_iter().map(f).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        items.iter().map(f).collect()
    }
}

/// `a()` and `b()`, potentially in parallel: `rayon::join` with the `parallel`
/// feature, `a` then `b` without. The two must be independent.
pub(crate) fn join<RA: Send, RB: Send>(
    a: impl FnOnce() -> RA + Send,
    b: impl FnOnce() -> RB + Send,
) -> (RA, RB) {
    #[cfg(feature = "parallel")]
    {
        rayon::join(a, b)
    }
    #[cfg(not(feature = "parallel"))]
    {
        (a(), b())
    }
}
