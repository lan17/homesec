//! Compressed packet bounds and borrowed H.264 / HEVC framing. Consumers
//! validate codec syntax, admission limits and parameter changes separately.

pub(crate) const MAX_PACKET_BYTES: usize = 2 * 1024 * 1024;

pub(crate) fn is_annex_b(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}

/// Split on three- and four-byte Annex B start codes. Leave empty NALs and
/// trailing zero bytes to the caller's framing or diagnostic policy.
pub(crate) fn annex_b_nals(bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    fn split_start_code(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
        let marker = memchr::memmem::find(bytes, &[0, 0, 1])?;
        let start = if marker > 0 && bytes[marker - 1] == 0 {
            marker - 1
        } else {
            marker
        };
        Some((&bytes[..start], &bytes[marker + 3..]))
    }

    let mut remaining = split_start_code(bytes).map(|(_, tail)| tail);
    std::iter::from_fn(move || {
        let data = remaining.take()?;
        if let Some((nal, tail)) = split_start_code(data) {
            remaining = Some(tail);
            Some(nal)
        } else {
            Some(data)
        }
    })
}

pub(crate) fn trimmed_annex_b_nals(bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    annex_b_nals(bytes).map(|mut nal| {
        while nal.last() == Some(&0) {
            nal = &nal[..nal.len() - 1];
        }
        nal
    })
}

/// Advance only past a complete AVC/HEVC NAL. Inspection uses the unconsumed
/// suffix to distinguish a malformed last unit from the end of a packet.
pub(crate) fn take_length_prefixed<'a>(data: &mut &'a [u8], width: usize) -> Option<&'a [u8]> {
    if !(1..=4).contains(&width) {
        return None;
    }
    let (header, payload) = data.split_at_checked(width)?;
    let size = header
        .iter()
        .fold(0usize, |n, byte| (n << 8) | usize::from(*byte));
    if size == 0 {
        return None;
    }
    let (nal, rest) = payload.split_at_checked(size)?;
    *data = rest;
    Some(nal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annex_b_boundaries_preserve_empty_nals_and_padding() {
        // Given: Mixed start codes with leading garbage, padding and adjacent markers.
        let bytes = [9, 0, 0, 1, 7, 0, 0, 0, 0, 1, 0, 0, 1, 8, 0, 0, 0, 0, 1];
        // When: The caller borrows the raw NALs without syntax validation.
        let nals = annex_b_nals(&bytes).collect::<Vec<_>>();
        // Then: Each start code is consumed exactly once, even at the end.
        assert_eq!(nals, [&[7, 0][..], &[], &[8, 0], &[]]);
        assert_eq!(annex_b_nals(&[7, 0, 0]).next(), None);
    }

    #[test]
    fn annex_b_finds_mixed_start_codes_across_large_slice_boundaries() {
        // Given: A large slice followed by a split three- or four-byte marker.
        for marker in [&[0, 0, 1][..], &[0, 0, 0, 1]] {
            let mut bytes = vec![0, 0, 0, 1, 0x65];
            bytes.resize(65_535, 0x55);
            bytes.extend_from_slice(marker);
            bytes.extend_from_slice(&[0x61, 0x80]);
            // When: Scanning to the next slice.
            let mut nals = annex_b_nals(&bytes);
            // Then: The marker belongs to neither slice.
            assert_eq!(nals.next(), Some(&bytes[4..65_535]));
            assert_eq!(nals.next(), Some(&[0x61, 0x80][..]));
            assert_eq!(nals.next(), None);
        }
    }

    #[test]
    fn trimmed_nals_keep_empty_units_visible_for_strict_callers() {
        // Given: Two start codes separated only by padding.
        let bytes = [0, 0, 1, 0, 0, 0, 0, 1, 8, 0, 0];
        // When: Reading a decoder or recording access unit.
        let nals: Vec<_> = trimmed_annex_b_nals(&bytes).collect();
        // Then: A caller can reject the empty unit without losing the following PPS.
        assert!(is_annex_b(&bytes));
        assert!(!is_annex_b(&bytes[1..]));
        assert_eq!(nals, [&[][..], &[8]]);
    }

    #[test]
    fn length_prefixes_are_bounded_and_borrow_exactly_one_unit() {
        // Given: Each valid prefix width, followed by one payload and another unit.
        for width in 1..=4 {
            let mut data = &[0, 0, 0, 2, 7, 1, 1, 8][4 - width..];
            // When: Consuming the first unit.
            let nal = take_length_prefixed(&mut data, width);
            // Then: Only the declared body is returned, preserving the next header.
            assert_eq!(nal, Some(&[7, 1][..]));
            assert_eq!(data, [1, 8]);
        }
        for bytes in [&[0u8][..], &[0, 0], &[0, 2], &[0, 2, 7]] {
            let mut data = bytes;
            assert_eq!(take_length_prefixed(&mut data, 2), None);
            assert_eq!(data, bytes);
        }
    }
}
