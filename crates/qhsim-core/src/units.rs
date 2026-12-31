//! Exact fixed-point units (no `f64` touches a Kalshi price, quantity or money).
//!
//! - Contract prices: integer pips of $0.0001 (`Px`), as in the Harvest bot.
//! - Contract quantities: integer hundredths of a contract (`Qty`); Kalshi `_fp` strings
//!   carry 2 decimals and fractional contracts exist.
//! - Index and spot values: integers scaled by 10¹⁰ (`E10`), enough for every CF print
//!   and relayed average seen (≤ 8 decimals) with headroom; BTC·10¹⁰·60 still fits i64.

pub type Px = i64;
pub type Qty = i64;
pub type E10 = i64;

/// Pips per dollar.
pub const PIPS: i64 = 10_000;
/// Centi-contracts per contract.
pub const CENTI: i64 = 100;
/// Scale of `E10` values.
pub const E10_SCALE: i64 = 10_000_000_000;

/// Parses a plain decimal string ("0.5400", "-14.00", "82816.73") into an integer scaled
/// by 10^`scale`. Fails on malformed text or on non-zero digits beyond `scale` (it never
/// rounds silently).
pub fn parse_scaled(text: &str, scale: u32) -> Option<i64> {
    let text = text.trim();
    let (negative, digits) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
    if whole.is_empty() && fraction.is_empty() {
        return None;
    }
    let mut value: i64 = 0;
    for byte in whole.bytes() {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(i64::from(byte - b'0'))?;
    }
    let mut places = 0_u32;
    for byte in fraction.bytes() {
        if !byte.is_ascii_digit() {
            return None;
        }
        if places < scale {
            value = value.checked_mul(10)?.checked_add(i64::from(byte - b'0'))?;
            places += 1;
        } else if byte != b'0' {
            return None;
        }
    }
    while places < scale {
        value = value.checked_mul(10)?;
        places += 1;
    }
    Some(if negative { -value } else { value })
}

pub fn parse_px(text: &str) -> Option<Px> {
    parse_scaled(text, 4)
}

pub fn parse_qty(text: &str) -> Option<Qty> {
    parse_scaled(text, 2)
}

pub fn parse_e10(text: &str) -> Option<E10> {
    parse_scaled(text, 10)
}

/// Like `parse_e10`, but digits beyond the 10th decimal are rounded half-up instead of
/// refused (some relayed indices, e.g. PEPE, print 11 decimals). Returns (value, rounded).
pub fn parse_e10_rounding(text: &str) -> Option<(E10, bool)> {
    if let Some(value) = parse_e10(text) {
        return Some((value, false));
    }
    let text = text.trim();
    let (whole, fraction) = text.split_once('.')?;
    if fraction.len() <= 10 || !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let kept = parse_e10(&format!("{whole}.{}", &fraction[..10]))?;
    let up = fraction.as_bytes()[10] >= b'5';
    let sign = if kept < 0 || whole.starts_with('-') { -1 } else { 1 };
    Some((kept + if up { sign } else { 0 }, true))
}

/// A JSON number (strike, Kraken price) → E10, via Rust's shortest round-trip decimal
/// representation of the f64 (so 82782.32 stays exactly 82782.32). Values with more
/// than 10 decimals are rounded to 10 (only spot prices can have them).
pub fn f64_to_e10(value: f64) -> Option<E10> {
    if !value.is_finite() {
        return None;
    }
    let text = format!("{value}");
    parse_e10(&text).or_else(|| {
        let scaled = value * E10_SCALE as f64;
        (scaled.abs() < 9.0e18).then(|| scaled.round() as i64)
    })
}

/// Pips → "0.46", "0.995", "0.0015".
pub fn fmt_px(pips: Px) -> String {
    fmt_scaled(pips, 4, 2)
}

/// Centi-contracts → "12", "0.37".
pub fn fmt_qty(centi: Qty) -> String {
    fmt_scaled(centi, 2, 0)
}

pub fn fmt_e10(value: E10) -> String {
    fmt_scaled(value, 10, 0)
}

/// Formats `value / 10^scale` with at least `min_places` decimals and no trailing zeros
/// beyond them.
pub fn fmt_scaled(value: i64, scale: u32, min_places: usize) -> String {
    let negative = value < 0;
    let magnitude = value.unsigned_abs();
    let divisor = 10_u64.pow(scale);
    let whole = magnitude / divisor;
    let mut fraction = format!("{:0width$}", magnitude % divisor, width = scale as usize);
    while fraction.len() > min_places && fraction.ends_with('0') {
        fraction.pop();
    }
    let sign = if negative { "-" } else { "" };
    if fraction.is_empty() {
        format!("{sign}{whole}")
    } else {
        format!("{sign}{whole}.{fraction}")
    }
}

/// Dollars of `pips · centi` products: price (pips) × quantity (centi) is in units of
/// $10⁻⁶ (1e-4 · 1e-2). Returned as micro-dollars.
pub fn notional_micros(px: Px, qty: Qty) -> i64 {
    px * qty
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_parsing_never_rounds() {
        assert_eq!(parse_px("0.4600"), Some(4600));
        assert_eq!(parse_px("0.0015"), Some(15));
        assert_eq!(parse_px("1.0000"), Some(10_000));
        assert_eq!(parse_px("0.00001"), None, "beyond 4 decimals and non-zero");
        assert_eq!(parse_px("0.46000"), Some(4600), "trailing zeros beyond the scale are fine");
        assert_eq!(parse_qty("9028.13"), Some(902_813));
        assert_eq!(parse_qty("-54.00"), Some(-5400));
        assert_eq!(parse_qty("0.375"), None);
        assert_eq!(parse_e10("1.40581717"), Some(14_058_171_700));
        assert_eq!(parse_e10("82816.73"), Some(828_167_300_000_000));
        assert_eq!(parse_e10_rounding("0.00000402266"), Some((40_227, true)));
        assert_eq!(parse_e10_rounding("1.5"), Some((15_000_000_000, false)));
        assert_eq!(parse_px("abc"), None);
        assert_eq!(parse_px(""), None);
        assert_eq!(parse_px("."), None);
    }

    #[test]
    fn json_numbers_keep_their_decimal_text() {
        assert_eq!(f64_to_e10(82782.32), Some(827_823_200_000_000));
        assert_eq!(f64_to_e10(0.183068), Some(1_830_680_000));
        assert_eq!(f64_to_e10(f64::NAN), None);
    }

    #[test]
    fn formatting() {
        assert_eq!(fmt_px(9950), "0.995");
        assert_eq!(fmt_px(4600), "0.46");
        assert_eq!(fmt_px(15), "0.0015");
        assert_eq!(fmt_qty(902_813), "9028.13");
        assert_eq!(fmt_qty(1200), "12");
        assert_eq!(fmt_e10(-14_058_171_700), "-1.40581717");
    }
}
