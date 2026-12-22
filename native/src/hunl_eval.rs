//! Rank a seven-card holding by category and successive four-bit kickers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Strength(pub u64);

/// Hand-rank categories match `poker_solver.evaluator.HandRank`
/// on the Python side.
#[allow(dead_code)]
const HAND_HIGH_CARD: u64 = 0;
const HAND_PAIR: u64 = 1;
const HAND_TWO_PAIR: u64 = 2;
const HAND_THREE_OF_A_KIND: u64 = 3;
const HAND_STRAIGHT: u64 = 4;
const HAND_FLUSH: u64 = 5;
const HAND_FULL_HOUSE: u64 = 6;
const HAND_FOUR_OF_A_KIND: u64 = 7;
const HAND_STRAIGHT_FLUSH: u64 = 8;

use arrayvec::ArrayVec;

/// Pack `(category, tb1..=tb5)` into a `Strength` value.
///
/// Tiebreakers must be in 0..=14 (rank values); unused slots pass 0. The
/// high byte holds the category; each tiebreaker takes 4 bits, ordered
/// high → low so lex-compare matches Python tuple compare.
fn pack(category: u64, tb1: u64, tb2: u64, tb3: u64, tb4: u64, tb5: u64) -> Strength {
    let v = (category << 56) | (tb1 << 52) | (tb2 << 48) | (tb3 << 44) | (tb4 << 40) | (tb5 << 36);
    Strength(v)
}

#[inline]
fn rank_of(card: u8) -> u8 {
    card >> 2
}

#[inline]
fn suit_of(card: u8) -> u8 {
    card & 3
}

/// Return the high card of the best straight, or 0 if none. Mirrors
/// `_straight_high(unique_ranks_desc)` in `poker_solver/evaluator.py`.
fn straight_high(unique_ranks_desc: &[u8]) -> u8 {
    if unique_ranks_desc.is_empty() {
        return 0;
    }
    // Wheel handling: if Ace (14) is present, append Ace-low (1).
    let mut ranks: Vec<i32> = unique_ranks_desc.iter().map(|&r| r as i32).collect();
    if ranks[0] == 14 {
        ranks.push(1);
    }
    if ranks.len() < 5 {
        return 0;
    }
    for i in 0..(ranks.len() - 4) {
        if ranks[i] - ranks[i + 4] == 4 {
            return ranks[i] as u8;
        }
    }
    0
}

/// Evaluate the best-five-of-N hand. `cards` must have len >= 5.
fn evaluate_n(cards: &[u8]) -> Strength {
    assert!(
        cards.len() >= 5,
        "evaluate_n needs at least 5 cards, got {}",
        cards.len()
    );

    // The river evaluator uses a fixed board plus two private cards.
    debug_assert!(
        cards.len() <= 7,
        "evaluate_n supports ≤7 cards, got {}",
        cards.len()
    );

    // ranks_desc: sorted descending, with duplicates (matches Python's
    // `sorted((c.rank for c in cards), reverse=True)`).
    let mut ranks_desc: ArrayVec<u8, 7> = cards.iter().map(|&c| rank_of(c)).collect();
    ranks_desc.sort_by(|a, b| b.cmp(a));

    // rank_counts: count of each rank
    let mut rank_counts: [u8; 15] = [0; 15];
    for &r in &ranks_desc {
        rank_counts[r as usize] += 1;
    }

    // suit_counts: count of each suit
    let mut suit_counts: [u8; 4] = [0; 4];
    for &c in cards {
        suit_counts[suit_of(c) as usize] += 1;
    }

    // Straight flush check: find flush suit (>=5 of one suit), then test
    // for a straight within that suit's ranks.
    let flush_suit: Option<u8> = suit_counts
        .iter()
        .enumerate()
        .find(|&(_, &n)| n >= 5)
        .map(|(s, _)| s as u8);

    if let Some(fs) = flush_suit {
        let mut flush_ranks_desc: ArrayVec<u8, 7> = cards
            .iter()
            .filter(|&&c| suit_of(c) == fs)
            .map(|&c| rank_of(c))
            .collect();
        flush_ranks_desc.sort_by(|a, b| b.cmp(a));
        let sf_high = straight_high(&flush_ranks_desc);
        if sf_high > 0 {
            return pack(HAND_STRAIGHT_FLUSH, sf_high as u64, 0, 0, 0, 0);
        }
    }

    // Grouped (count desc, rank desc) — Python's `sorted(rank_counts.items(),
    // key=lambda x: (-x[1], -x[0]))`. Build a list of (count, rank) pairs.
    let mut grouped: ArrayVec<(u8, u8), 13> = ArrayVec::new();
    for rank in (2..=14u8).rev() {
        let cnt = rank_counts[rank as usize];
        if cnt > 0 {
            grouped.push((cnt, rank));
        }
    }
    // Sort by (count desc, rank desc). Since `rank` already iterates high→low,
    // a stable sort by count desc preserves the high-rank-first order within
    // equal counts.
    grouped.sort_by_key(|b| std::cmp::Reverse(b.0));

    // Four of a kind
    if grouped[0].0 == 4 {
        let quad = grouped[0].1;
        // Kicker = highest rank != quad
        let kicker = ranks_desc.iter().copied().find(|&r| r != quad).unwrap_or(0);
        return pack(HAND_FOUR_OF_A_KIND, quad as u64, kicker as u64, 0, 0, 0);
    }

    // Full house — trips + (pair or another trip)
    if grouped[0].0 == 3 {
        for &(cnt, r) in &grouped[1..] {
            if cnt >= 2 {
                let trips = grouped[0].1;
                return pack(HAND_FULL_HOUSE, trips as u64, r as u64, 0, 0, 0);
            }
        }
    }

    // Flush (no straight flush already handled)
    if let Some(fs) = flush_suit {
        let mut top5: ArrayVec<u8, 7> = cards
            .iter()
            .filter(|&&c| suit_of(c) == fs)
            .map(|&c| rank_of(c))
            .collect();
        top5.sort_by(|a, b| b.cmp(a));
        top5.truncate(5);
        return pack(
            HAND_FLUSH,
            top5[0] as u64,
            top5[1] as u64,
            top5[2] as u64,
            top5[3] as u64,
            top5[4] as u64,
        );
    }

    // Straight — use unique ranks descending
    let mut unique_desc: ArrayVec<u8, 13> = ArrayVec::new();
    for rank in (2..=14u8).rev() {
        if rank_counts[rank as usize] > 0 {
            unique_desc.push(rank);
        }
    }
    let s_high = straight_high(&unique_desc);
    if s_high > 0 {
        return pack(HAND_STRAIGHT, s_high as u64, 0, 0, 0, 0);
    }

    // Three of a kind
    if grouped[0].0 == 3 {
        let trips = grouped[0].1;
        let mut kickers: ArrayVec<u8, 7> =
            ranks_desc.iter().copied().filter(|&r| r != trips).collect();
        kickers.truncate(2);
        let k0 = *kickers.first().unwrap_or(&0);
        let k1 = *kickers.get(1).unwrap_or(&0);
        return pack(
            HAND_THREE_OF_A_KIND,
            trips as u64,
            k0 as u64,
            k1 as u64,
            0,
            0,
        );
    }

    // Two pair
    if grouped[0].0 == 2 && grouped.len() >= 2 && grouped[1].0 == 2 {
        let p1 = grouped[0].1;
        let p2 = grouped[1].1;
        let kicker = ranks_desc
            .iter()
            .copied()
            .find(|&r| r != p1 && r != p2)
            .unwrap_or(0);
        return pack(HAND_TWO_PAIR, p1 as u64, p2 as u64, kicker as u64, 0, 0);
    }

    // One pair
    if grouped[0].0 == 2 {
        let pair = grouped[0].1;
        let mut kickers: ArrayVec<u8, 7> =
            ranks_desc.iter().copied().filter(|&r| r != pair).collect();
        kickers.truncate(3);
        let k0 = *kickers.first().unwrap_or(&0);
        let k1 = *kickers.get(1).unwrap_or(&0);
        let k2 = *kickers.get(2).unwrap_or(&0);
        return pack(HAND_PAIR, pair as u64, k0 as u64, k1 as u64, k2 as u64, 0);
    }

    // High card — top 5 ranks descending
    let top5: ArrayVec<u8, 7> = ranks_desc.iter().take(5).copied().collect();
    pack(
        HAND_HIGH_CARD,
        *top5.first().unwrap_or(&0) as u64,
        *top5.get(1).unwrap_or(&0) as u64,
        *top5.get(2).unwrap_or(&0) as u64,
        *top5.get(3).unwrap_or(&0) as u64,
        *top5.get(4).unwrap_or(&0) as u64,
    )
}

impl Strength {
    pub fn evaluate_7(cards: &[u8; 7]) -> Strength {
        evaluate_n(cards)
    }
}
