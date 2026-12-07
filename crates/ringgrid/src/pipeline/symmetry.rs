//! The one access point to the lattice symmetry group (D4 rect, D6 hex).
//!
//! `projective_grid` hands the group out as a slice
//! ([`LatticeKind::symmetry_transforms`]) whose *order* is an upstream
//! implementation detail — projective-grid 0.15 reorders it. Every selection
//! the pipeline makes among symmetries (relative-frame canonicalization,
//! the decoded-ID vote, the dot-evidence ranking) must therefore be keyed by
//! the transform itself ([`symmetry_key`]), never by its index in the table.
//! All table reads go through [`symmetry_table`] (a `clippy.toml`
//! `disallowed-methods` entry keeps it that way), and under `cfg(test)` that
//! function can permute the table ([`with_symmetry_order`]) so tests can check
//! the output does not depend on the order.

use std::borrow::Cow;

use projective_grid::{LatticeKind, expert::lattice::GridTransform};

/// Total order on lattice transforms: the row-major linear part, then the
/// translation. The canonical tie-break wherever symmetries compete; the
/// relative→board [`CoordMap`](super::anchor::CoordMap) key has the same shape
/// and order.
pub(crate) type TransformKey = ([[i32; 2]; 2], [i32; 2]);

/// The canonical tie-break key of a lattice transform (see [`TransformKey`]).
pub(crate) fn symmetry_key(g: GridTransform) -> TransformKey {
    (g.matrix(), g.translation())
}

/// The coordinate symmetry group of `kind`, in no guaranteed order.
///
/// Callers must not let the order decide anything: break ties with
/// [`symmetry_key`]. Under `cfg(test)` the order follows the current thread's
/// [`SymmetryOrder`].
pub(crate) fn symmetry_table(kind: LatticeKind) -> Cow<'static, [GridTransform]> {
    #[allow(clippy::disallowed_methods)] // the single sanctioned read
    let table = kind.symmetry_transforms();
    #[cfg(test)]
    {
        test_order::permute(table)
    }
    #[cfg(not(test))]
    {
        Cow::Borrowed(table)
    }
}

#[cfg(test)]
pub(crate) use test_order::{
    SymmetryOrder, TEST_ORDERS, assert_order_independent, with_symmetry_order,
};

#[cfg(test)]
mod test_order {
    use super::*;
    use std::cell::Cell;

    /// Order in which [`symmetry_table`] returns the group on this thread.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum SymmetryOrder {
        /// Upstream order.
        Natural,
        /// Upstream order reversed.
        Reversed,
        /// A deterministic Fisher–Yates shuffle with the given seed.
        Shuffled(u64),
    }

    /// The orders order-independence tests sweep: upstream, reversed, and
    /// shuffles (each a non-identity permutation of both tables, checked in
    /// this module's tests).
    pub(crate) const TEST_ORDERS: [SymmetryOrder; 5] = [
        SymmetryOrder::Natural,
        SymmetryOrder::Reversed,
        SymmetryOrder::Shuffled(1),
        SymmetryOrder::Shuffled(7),
        SymmetryOrder::Shuffled(0x5EED),
    ];

    thread_local! {
        static ORDER: Cell<SymmetryOrder> = const { Cell::new(SymmetryOrder::Natural) };
    }

    /// Run `f` with [`symmetry_table`] returning the group in `order` on this
    /// thread; the previous order is restored afterwards, also on panic.
    pub(crate) fn with_symmetry_order<R>(order: SymmetryOrder, f: impl FnOnce() -> R) -> R {
        struct Restore(SymmetryOrder);
        impl Drop for Restore {
            fn drop(&mut self) {
                ORDER.with(|o| o.set(self.0));
            }
        }
        let _restore = Restore(ORDER.with(|o| o.replace(order)));
        f()
    }

    /// Run `f` under every order of [`TEST_ORDERS`] and assert it returns the
    /// same value each time; returns that value.
    pub(crate) fn assert_order_independent<T: PartialEq + std::fmt::Debug>(
        what: &str,
        f: impl Fn() -> T,
    ) -> T {
        let natural = with_symmetry_order(SymmetryOrder::Natural, &f);
        for order in TEST_ORDERS.into_iter().skip(1) {
            let got = with_symmetry_order(order, &f);
            assert_eq!(got, natural, "{what}: {order:?} differs from Natural");
        }
        natural
    }

    pub(super) fn permute(table: &'static [GridTransform]) -> Cow<'static, [GridTransform]> {
        match ORDER.with(Cell::get) {
            SymmetryOrder::Natural => Cow::Borrowed(table),
            SymmetryOrder::Reversed => Cow::Owned(table.iter().rev().copied().collect()),
            SymmetryOrder::Shuffled(seed) => {
                let mut v = table.to_vec();
                // SplitMix64.
                let mut state = seed;
                let mut next = || {
                    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^ (z >> 31)
                };
                for i in (1..v.len()).rev() {
                    let j = (next() % (i as u64 + 1)) as usize;
                    v.swap(i, j);
                }
                Cow::Owned(v)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [LatticeKind; 2] = [LatticeKind::Square, LatticeKind::Hex];

    fn sorted_keys(table: &[GridTransform]) -> Vec<TransformKey> {
        let mut keys: Vec<_> = table.iter().map(|&g| symmetry_key(g)).collect();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn every_test_order_permutes_the_table() {
        for kind in KINDS {
            let natural = symmetry_table(kind).into_owned();
            let keys = sorted_keys(&natural);
            keys.windows(2)
                .for_each(|w| assert!(w[0] < w[1], "{kind:?}: keys are distinct"));
            for order in TEST_ORDERS {
                let table = with_symmetry_order(order, || symmetry_table(kind).into_owned());
                assert_eq!(sorted_keys(&table), keys, "{kind:?} {order:?}");
                if order != SymmetryOrder::Natural {
                    assert_ne!(table, natural, "{kind:?} {order:?} is the identity");
                }
            }
        }
    }

    #[test]
    fn order_is_restored_after_a_panic() {
        let caught = std::panic::catch_unwind(|| {
            with_symmetry_order(SymmetryOrder::Reversed, || panic!("inside"))
        });
        assert!(caught.is_err());
        #[allow(clippy::disallowed_methods)]
        let upstream = LatticeKind::Hex.symmetry_transforms();
        assert_eq!(&*symmetry_table(LatticeKind::Hex), upstream);
    }
}
