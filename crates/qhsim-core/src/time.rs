//! Calendar helpers: civil dates, RFC 3339, US Eastern offset, Kalshi ticker dates.

/// Days since 1970-01-01 → (year, month, day).
pub fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

/// (year, month, day) → days since 1970-01-01.
pub fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year.rem_euclid(400);
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// US Eastern offset from UTC in hours at `utc_ms` (−4 in daylight time, −5 otherwise;
/// daylight time from 02:00 local on the second Sunday of March to 02:00 local on the
/// first Sunday of November). Same rule as the Harvest bot.
pub fn eastern_offset_hours(utc_ms: i64) -> i64 {
    let seconds = utc_ms.div_euclid(1000);
    let (year, ..) = civil_from_days(seconds.div_euclid(86_400));
    let nth_sunday = |month: i64, nth: i64| {
        let first = days_from_civil(year, month, 1);
        let weekday = (first + 4).rem_euclid(7); // 1970-01-01 was a Thursday; 0 = Sunday
        first + (7 - weekday) % 7 + 7 * (nth - 1)
    };
    let dst_start = nth_sunday(3, 2) * 86_400 + 7 * 3600;
    let dst_end = nth_sunday(11, 1) * 86_400 + 6 * 3600;
    if seconds >= dst_start && seconds < dst_end {
        -4
    } else {
        -5
    }
}

/// An Eastern wall-clock time → UTC ms. Ambiguous/missing hours at the DST switches
/// resolve with the offset in force one hour later (they never matter for Kalshi closes).
pub fn eastern_to_utc_ms(year: i64, month: i64, day: i64, hour: i64, minute: i64) -> i64 {
    let local_ms = (days_from_civil(year, month, day) * 86_400 + hour * 3600 + minute * 60) * 1000;
    // Try EDT first, then check.
    let guess = local_ms + 4 * 3_600_000;
    let offset = eastern_offset_hours(guess);
    local_ms - offset * 3_600_000
}

/// Parses RFC 3339 timestamps ("2026-10-09T08:15:00Z", optional fraction, `Z` or a
/// `±HH:MM` offset) into Unix ms.
pub fn parse_rfc3339_ms(text: &str) -> Option<i64> {
    let text = text.trim();
    let (text, offset_minutes) = match text.strip_suffix('Z').or_else(|| text.strip_suffix('z')) {
        Some(rest) => (rest, 0),
        None => {
            let split = text.len().checked_sub(6)?;
            let (rest, offset) = (text.get(..split)?, text.get(split..)?);
            let sign = match offset.as_bytes().first()? {
                b'+' => 1,
                b'-' => -1,
                _ => return None,
            };
            let (hours, minutes) = offset[1..].split_once(':')?;
            (rest, sign * (hours.parse::<i64>().ok()? * 60 + minutes.parse::<i64>().ok()?))
        }
    };
    let (date, time) = text.split_once('T')?;
    let mut date = date.split('-');
    let year: i64 = date.next()?.parse().ok()?;
    let month: i64 = date.next()?.parse().ok()?;
    let day: i64 = date.next()?.parse().ok()?;
    let (hms, fraction) = time.split_once('.').unwrap_or((time, ""));
    let mut hms = hms.split(':');
    let hour: i64 = hms.next()?.parse().ok()?;
    let minute: i64 = hms.next()?.parse().ok()?;
    let second: i64 = hms.next()?.parse().ok()?;
    let millis: i64 = if fraction.is_empty() { 0 } else { format!("{:0<3}", &fraction[..fraction.len().min(3)]).parse().ok()? };
    let local = (days_from_civil(year, month, day) * 86_400 + hour * 3600 + minute * 60 + second) * 1000 + millis;
    Some(local - offset_minutes * 60_000)
}

/// Unix ms → "YYYY-MM-DD".
pub fn utc_date(ms: i64) -> String {
    let (year, month, day) = civil_from_days(ms.div_euclid(86_400_000));
    format!("{year:04}-{month:02}-{day:02}")
}

/// Unix ms → "YYYY-MM-DD HH:MM:SS.mmm".
pub fn utc_stamp(ms: i64) -> String {
    let secs = ms.div_euclid(1000).rem_euclid(86_400);
    format!("{} {:02}:{:02}:{:02}.{:03}", utc_date(ms), secs / 3600, secs % 3600 / 60, secs % 60, ms.rem_euclid(1000))
}

const MONTHS: [&str; 12] = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];

/// Kalshi event date codes (Eastern time): "26OCT100615" (yy MON dd HH MM, 15-minute
/// series) or "26OCT1011" (yy MON dd HH, hourly series) → the close time in UTC ms.
pub fn event_code_close_ms(code: &str) -> Option<i64> {
    let bytes = code.as_bytes();
    if !(bytes.len() == 9 || bytes.len() == 11) || !code.is_ascii() {
        return None;
    }
    let year: i64 = 2000 + code.get(0..2)?.parse::<i64>().ok()?;
    let month = MONTHS.iter().position(|month| *month == &code[2..5])? as i64 + 1;
    let day: i64 = code.get(5..7)?.parse().ok()?;
    let hour: i64 = code.get(7..9)?.parse().ok()?;
    let minute: i64 = if bytes.len() == 11 { code.get(9..11)?.parse().ok()? } else { 0 };
    if !(1..=31).contains(&day) || hour > 23 || minute > 59 {
        return None;
    }
    Some(eastern_to_utc_ms(year, month, day, hour, minute))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eastern_codes_map_to_utc() {
        // 2026-10-10 06:15 EDT = 10:15 UTC.
        assert_eq!(event_code_close_ms("26OCT100615"), parse_rfc3339_ms("2026-10-10T10:15:00Z"));
        // 2026-10-10 11:00 EDT = 15:00 UTC.
        assert_eq!(event_code_close_ms("26OCT1011"), parse_rfc3339_ms("2026-10-10T15:00:00Z"));
        // Winter: 2026-12-09 13:15 EST = 18:15 UTC.
        assert_eq!(event_code_close_ms("26DEC091315"), parse_rfc3339_ms("2026-12-09T18:15:00Z"));
        // August (EDT): KXBTC15M-26AUG120230-30 closes 06:30 UTC.
        assert_eq!(event_code_close_ms("26AUG120230"), parse_rfc3339_ms("2026-08-12T06:30:00Z"));
        assert_eq!(event_code_close_ms("26XYZ100615"), None);
    }

    #[test]
    fn rfc3339_variants() {
        assert_eq!(parse_rfc3339_ms("2026-08-24T06:42:02Z"), Some(1_787_553_722_000));
        assert_eq!(parse_rfc3339_ms("2026-08-24T02:42:02-04:00"), Some(1_787_553_722_000));
        assert_eq!(parse_rfc3339_ms("2026-10-10T10:29:50.190689Z"), Some(1_791_628_190_190));
        assert_eq!(utc_stamp(1_791_628_190_190), "2026-10-10 10:29:50.190");
    }
}
