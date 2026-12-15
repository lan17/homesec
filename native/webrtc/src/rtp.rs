//! Bounded H.264 assembly shared by native RTSP and the private FFmpeg handoff.
//! FFmpeg additionally supplies Opus packets through its local RTP handoff.
//! WebRTC packetization, encryption and retransmission belong to str0m.

use crate::packet::{MAX_PACKET_BYTES, take_length_prefixed};
use std::sync::Arc;

pub struct EncodedFrame {
    pub timestamp: u32,
    pub keyframe: bool,
    /// Annex B access unit, including current SPS/PPS before each keyframe.
    pub data: Arc<[u8]>,
}

pub enum Event {
    Info { profile_level_id: u32 },
    Frame(EncodedFrame),
    Audio { timestamp: u32, data: Arc<[u8]> },
}

pub(crate) const MAX_PARAMETER_BYTES: usize = 4096;

pub(crate) fn append_parameter_sets(output: &mut Vec<u8>, sps: &[u8], pps: &[u8]) {
    for parameter in [sps, pps] {
        output.extend_from_slice(&[0, 0, 0, 1]);
        output.extend_from_slice(parameter);
    }
}

pub struct Packet<'a> {
    pub timestamp: u32,
    pub sequence: u16,
    pub marker: bool,
    pub payload_type: u8,
    pub payload: &'a [u8],
}

#[cfg(test)]
impl<'a> Packet<'a> {
    pub fn parse(data: &'a [u8]) -> Option<Self> {
        if data.len() < 12 || data[0] >> 6 != 2 {
            return None;
        }
        let mut start = 12 + usize::from(data[0] & 15) * 4;
        if data[0] & 0x10 != 0 {
            let header = data.get(start..start + 4)?;
            start += 4 + usize::from(u16::from_be_bytes([header[2], header[3]])) * 4;
        }
        let mut end = data.len();
        if data[0] & 0x20 != 0 {
            let padding = usize::from(*data.last()?);
            if padding == 0 || padding > end.saturating_sub(start) {
                return None;
            }
            end -= padding;
        }
        let payload = data.get(start..end)?;
        if payload.is_empty() {
            return None;
        }
        Some(Self {
            timestamp: u32::from_be_bytes(data[4..8].try_into().ok()?),
            sequence: u16::from_be_bytes(data[2..4].try_into().ok()?),
            marker: data[1] & 0x80 != 0,
            payload_type: data[1] & 0x7f,
            payload,
        })
    }
}

pub struct Frame {
    #[cfg(test)]
    pub timestamp: u32,
    pub keyframe: bool,
    pub data: Vec<u8>,
}

/// Never deliver a partial access unit or dependent frames after input loss.
#[derive(Default)]
pub struct H264Assembler {
    timestamp: Option<u32>,
    expected_sequence: Option<u16>,
    data: Vec<u8>,
    fragment_start: Option<(usize, u8)>,
    damaged: bool,
    keyframe: bool,
    recovering: bool,
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
}

impl H264Assembler {
    /// Initialize parameter sets supplied only in the camera's SDP.
    pub fn seed_parameter_sets(&mut self, sps: &[u8], pps: &[u8]) -> bool {
        if sps.is_empty()
            || pps.is_empty()
            || sps.len() > MAX_PARAMETER_BYTES
            || pps.len() > MAX_PARAMETER_BYTES
            || sps[0] & 0x9f != 7
            || pps[0] & 0x9f != 8
        {
            return false;
        }
        self.sps = Some(sps.to_vec());
        self.pps = Some(pps.to_vec());
        true
    }

    pub fn parameter_sets(&self) -> Option<(&[u8], &[u8])> {
        Some((self.sps.as_deref()?, self.pps.as_deref()?))
    }

    pub fn push(&mut self, packet: Packet<'_>) -> Option<Frame> {
        if packet.payload_type != 96 {
            return None;
        }
        let gap = self.expected_sequence.is_some_and(|v| v != packet.sequence);
        let empty = packet.payload.is_empty();
        // Count contiguous padding, but leave a real gap pending until media
        // arrives. Padding timestamps do not identify the damaged picture.
        if !empty || !gap {
            self.expected_sequence = Some(packet.sequence.wrapping_add(1));
        }
        if empty {
            self.discard_damaged_frame();
            return None;
        }
        let new_frame = self.timestamp != Some(packet.timestamp);
        if new_frame {
            if !self.data.is_empty() || self.fragment_start.is_some() {
                self.recovering = true;
            }
            self.timestamp = Some(packet.timestamp);
            self.data.clear();
            self.fragment_start = None;
            self.damaged = false;
            self.keyframe = false;
        }
        if gap || self.damaged || !self.append_payload(packet.payload) {
            self.discard_damaged_frame();
            return None;
        }
        if !packet.marker {
            return None;
        }
        if self.fragment_start.is_some() {
            self.discard_damaged_frame();
            return None;
        }
        if self.data.is_empty() {
            // An empty aggregate has no partial picture to discard. A complete
            // keyframe at this same timestamp can still restore the stream.
            self.recovering = true;
            return None;
        }
        let has_idr = std::mem::take(&mut self.keyframe);
        let parameters = self.parameter_sets().filter(|_| has_idr);
        let keyframe = parameters.is_some();
        if self.recovering && !keyframe {
            self.data.clear();
            return None;
        }
        let data = if let Some((sps, pps)) = parameters {
            let size = self.data.len() + sps.len() + pps.len() + 8;
            if size > MAX_PACKET_BYTES {
                self.discard_damaged_frame();
                return None;
            }
            let mut output = Vec::with_capacity(size);
            append_parameter_sets(&mut output, sps, pps);
            output.extend_from_slice(&self.data);
            self.recovering = false;
            self.data.clear();
            output
        } else {
            std::mem::take(&mut self.data)
        };
        Some(Frame {
            #[cfg(test)]
            timestamp: packet.timestamp,
            keyframe,
            data,
        })
    }

    fn discard_damaged_frame(&mut self) {
        // A fragment offset is valid only for the assembly buffer that owns it.
        self.fragment_start = None;
        self.data.clear();
        self.damaged = true;
        self.recovering = true;
    }

    fn append_payload(&mut self, payload: &[u8]) -> bool {
        if payload[0] & 0x80 != 0 {
            return false;
        }
        match payload[0] & 31 {
            1..=23 => {
                if self.fragment_start.is_some() {
                    return false;
                }
                self.append_nal(payload)
            }
            24 => {
                if self.fragment_start.is_some() {
                    return false;
                }
                let mut remaining = &payload[1..];
                while !remaining.is_empty() {
                    let Some(nal) = take_length_prefixed(&mut remaining, 2) else {
                        return false;
                    };
                    if !self.append_nal(nal) {
                        return false;
                    }
                }
                true
            }
            28 => {
                if payload.len() < 3 || payload[1] & 0x20 != 0 {
                    return false;
                }
                let start = payload[1] & 0x80 != 0;
                let end = payload[1] & 0x40 != 0;
                let nal_type = payload[1] & 31;
                if !(1..=23).contains(&nal_type) || (start && end) {
                    return false;
                }
                if start {
                    if self.fragment_start.is_some() {
                        return false;
                    }
                    self.fragment_start = Some((self.data.len(), (payload[0] & 0xe0) | nal_type));
                    self.keyframe |= nal_type == 5;
                    self.data
                        .extend_from_slice(&[0, 0, 0, 1, (payload[0] & 0xe0) | nal_type]);
                } else if !self
                    .fragment_start
                    .is_some_and(|(_, header)| header == (payload[0] & 0xe0) | nal_type)
                {
                    return false;
                }
                if self.data.len() + payload.len() - 2 > MAX_PACKET_BYTES {
                    return false;
                }
                self.data.extend_from_slice(&payload[2..]);
                if end {
                    let (offset, _) = self.fragment_start.take().unwrap_or_default();
                    let nal = &self.data[offset + 4..];
                    match nal_type {
                        7 | 8 if nal.len() > MAX_PARAMETER_BYTES => return false,
                        7 => self.sps = Some(nal.to_vec()),
                        8 => self.pps = Some(nal.to_vec()),
                        _ => {}
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn append_nal(&mut self, nal: &[u8]) -> bool {
        let kind = nal[0] & 31;
        if nal[0] & 0x80 != 0
            || !(1..=23).contains(&kind)
            || self.data.len() + nal.len() + 4 > MAX_PACKET_BYTES
        {
            return false;
        }
        match kind {
            7 | 8 if nal.len() > MAX_PARAMETER_BYTES => return false,
            7 => self.sps = Some(nal.to_vec()),
            8 => self.pps = Some(nal.to_vec()),
            5 => self.keyframe = true,
            _ => {}
        }
        self.data.extend_from_slice(&[0, 0, 0, 1]);
        self.data.extend_from_slice(nal);
        true
    }
}

#[derive(Default)]
pub struct TimestampClock {
    previous: Option<u32>,
    extended: u64,
}

impl TimestampClock {
    pub fn extend(&mut self, value: u32) -> Option<u64> {
        if let Some(previous) = self.previous {
            let difference = value.wrapping_sub(previous);
            if difference > i32::MAX as u32 {
                return None;
            }
            self.extended += u64::from(difference);
        } else {
            self.extended = u64::from(value);
        }
        self.previous = Some(value);
        Some(self.extended)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(seq: u16, timestamp: u32, marker: bool, payload: &[u8]) -> Packet<'_> {
        Packet {
            sequence: seq,
            timestamp,
            marker,
            payload_type: 96,
            payload,
        }
    }

    fn parameters(assembler: &mut H264Assembler, seq: u16) {
        assembler.push(packet(seq, 0, false, &[0x67, 0x42, 0, 31]));
        assembler.push(packet(seq + 1, 0, true, &[0x68, 1]));
    }

    #[test]
    fn interframes_only_contain_their_own_slices() {
        // Given: A keyframe followed by a multi-slice interframe.
        let mut assembler = H264Assembler::default();
        parameters(&mut assembler, 1);
        let idr = assembler.push(packet(3, 9000, true, &[0x65, 1])).unwrap();
        assembler.push(packet(4, 12000, false, &[0x61, 2]));
        // When: Two successive interframes are delivered.
        let first = assembler.push(packet(5, 12000, true, &[0x61, 3])).unwrap();
        let second = assembler.push(packet(6, 15000, true, &[0x61, 4])).unwrap();
        // Then: Only the keyframe has a parameter prefix and the frames stay independent.
        assert!(idr.keyframe && !first.keyframe && !second.keyframe);
        assert_eq!(first.data, [0, 0, 0, 1, 0x61, 2, 0, 0, 0, 1, 0x61, 3]);
        assert_eq!(second.data, [0, 0, 0, 1, 0x61, 4]);
    }

    #[test]
    fn sdp_parameters_initialize_idr_and_inband_updates_replace_them() {
        // Given: a camera supplies initial parameter sets through SDP only.
        let mut assembler = H264Assembler::default();
        let original_sps = [0x67, 0x42, 0, 31];
        let pps = [0x68, 1];
        assert!(assembler.seed_parameter_sets(&original_sps, &pps));
        // When: an IDR arrives, followed by a new in-band SPS and another IDR.
        let initial = assembler.push(packet(1, 9000, true, &[0x65, 1])).unwrap();
        let updated_sps = [0x67, 0x42, 0xe0, 31];
        assert!(
            assembler
                .push(packet(2, 18000, false, &updated_sps))
                .is_none()
        );
        let updated = assembler.push(packet(3, 18000, true, &[0x65, 2])).unwrap();
        // Then: every decodable keyframe includes the corresponding parameter sets.
        assert!(initial.keyframe && updated.keyframe);
        assert_eq!(&initial.data[4..8], &original_sps);
        assert_eq!(&updated.data[4..8], &updated_sps);
        assert_eq!(
            assembler.parameter_sets(),
            Some((&updated_sps[..], &pps[..]))
        );
    }

    #[test]
    fn keyframe_budget_includes_cached_parameter_sets() {
        // Given: The complete IDR fits exactly with three start codes, SPS and PPS.
        let mut assembler = H264Assembler::default();
        let sps = [0x67, 0x42, 0, 31];
        let pps = [0x68, 1];
        assert!(assembler.seed_parameter_sets(&sps, &pps));
        let mut idr = vec![1; MAX_PACKET_BYTES - 12 - sps.len() - pps.len()];
        idr[0] = 0x65;
        let exact = assembler.push(packet(1, 9000, true, &idr)).unwrap();

        // When: One more byte would overflow only after adding decoder parameters.
        idr.push(1);
        let oversized = assembler.push(packet(2, 18000, true, &idr));
        let dependent = assembler.push(packet(3, 27000, true, &[0x61, 1]));
        let recovered = assembler.push(packet(4, 36000, true, &[0x65, 2]));

        // Then: Drop the oversized picture and dependents until the next IDR.
        assert_eq!(exact.data.len(), MAX_PACKET_BYTES);
        assert!(oversized.is_none() && dependent.is_none());
        assert!(recovered.unwrap().keyframe);
    }

    #[test]
    fn a_new_access_unit_at_the_same_timestamp_does_not_inherit_idr_status() {
        // Given: One complete IDR has already been emitted.
        let mut assembler = H264Assembler::default();
        parameters(&mut assembler, 1);
        let idr = assembler.push(packet(3, 9000, true, &[0x65, 1])).unwrap();
        // When: A camera repeats the timestamp on a separate marked non-IDR.
        let next = assembler.push(packet(4, 9000, true, &[0x61, 2])).unwrap();
        // Then: The second picture carries only its own slices.
        assert!(idr.keyframe && !next.keyframe);
        assert_eq!(next.data, [0, 0, 0, 1, 0x61, 2]);
    }

    #[test]
    fn oversized_fragmented_access_unit_is_dropped_then_keyframe_recovers() {
        // Given: SDP initialization and a FU-A stream that exceeds the byte budget.
        let mut assembler = H264Assembler::default();
        assert!(assembler.seed_parameter_sets(&[0x67, 0x42, 0, 31], &[0x68, 1]));
        let mut fragment = vec![1; 60_000];
        fragment[..2].copy_from_slice(&[0x7c, 0x85]);
        assert!(assembler.push(packet(1, 9000, false, &fragment)).is_none());
        // When: contiguous fragments exceed 2 MiB before the FU-A end marker.
        fragment[1] = 0x05;
        for sequence in 2..=40 {
            assert!(
                assembler
                    .push(packet(sequence, 9000, false, &fragment))
                    .is_none()
            );
        }
        let oversized_end = assembler.push(packet(41, 9000, true, &[0x7c, 0x45, 1]));
        let dependent = assembler.push(packet(42, 18000, true, &[0x61, 2]));
        let recovered = assembler.push(packet(43, 27000, true, &[0x65, 3]));
        // Then: oversize media and its dependents drop; a complete IDR recovers.
        assert!(oversized_end.is_none());
        assert!(dependent.is_none());
        assert!(recovered.unwrap().keyframe);
    }

    #[test]
    fn empty_payload_damages_current_access_unit_without_panicking() {
        // Given: a fragmented IDR is in progress in a native packet handoff.
        let mut assembler = H264Assembler::default();
        assert!(assembler.seed_parameter_sets(&[0x67, 0x42, 0, 31], &[0x68, 1]));
        assert!(
            assembler
                .push(packet(1, 9000, false, &[0x7c, 0x85, 1]))
                .is_none()
        );
        // When: an empty payload interrupts the fragmented frame.
        let empty = assembler.push(packet(2, 9000, false, &[]));
        let end = assembler.push(packet(3, 9000, true, &[0x7c, 0x45, 2]));
        let dependent = assembler.push(packet(4, 18000, true, &[0x61, 1]));
        let recovered = assembler.push(packet(5, 27000, true, &[0x65, 2]));
        // Then: invalid media and dependent frames drop until a fresh keyframe.
        assert!(empty.is_none() && end.is_none() && dependent.is_none());
        assert!(recovered.unwrap().keyframe);
    }

    #[test]
    fn empty_payload_does_not_hide_the_next_complete_keyframe() {
        // Given: A camera emits an empty packet between complete pictures.
        let mut assembler = H264Assembler::default();
        parameters(&mut assembler, 1);
        assert!(assembler.push(packet(3, 9000, true, &[0x65, 1])).is_some());
        let empty = assembler.push(packet(4, 18000, true, &[]));

        // When: The next sequence number begins a fresh IDR.
        let next = assembler.push(packet(5, 27000, true, &[0x65, 2]));

        // Then: The empty packet is discarded without creating a second, artificial gap.
        assert!(empty.is_none());
        assert!(next.is_some_and(|frame| frame.keyframe));
    }

    #[test]
    fn empty_payload_after_packet_loss_does_not_hide_a_missing_idr_slice() {
        // Given: The first IDR slice is lost. Padding may use either picture's timestamp.
        for padding in [&[9000][..], &[18000], &[9000, 13500, 18000]] {
            let mut assembler = H264Assembler::default();
            parameters(&mut assembler, 1);
            assert!(assembler.push(packet(3, 9000, true, &[0x65, 1])).is_some());

            // When: One or more empty packets precede the surviving slice.
            let mut seq = 5;
            for &timestamp in padding {
                assert!(assembler.push(packet(seq, timestamp, false, &[])).is_none());
                seq += 1;
            }
            let partial = assembler.push(packet(seq, 18000, true, &[0x65, 0x4e]));
            let dependent = assembler.push(packet(seq + 1, 27000, true, &[0x61, 1]));
            let recovered = assembler.push(packet(seq + 2, 36000, true, &[0x65, 2]));

            // Then: Only the complete keyframe resumes delivery.
            assert!(partial.is_none(), "padding timestamps {padding:?}");
            assert!(dependent.is_none());
            assert!(recovered.unwrap().keyframe);
        }
    }

    #[test]
    fn empty_initial_packet_does_not_hide_in_band_parameters() {
        // Given: The stream starts with an empty packet before in-band SPS and PPS.
        let mut assembler = H264Assembler::default();
        let empty = assembler.push(packet(1, 0, true, &[]));
        parameters(&mut assembler, 2);

        // When: A complete IDR arrives on the next timestamp.
        let next = assembler.push(packet(4, 9000, true, &[0x65, 2]));

        // Then: The decoder can start without waiting for another parameter update.
        assert!(empty.is_none());
        assert!(next.is_some_and(|frame| frame.keyframe));
    }

    #[test]
    fn empty_aggregate_allows_a_complete_keyframe_at_the_same_timestamp() {
        // Given: A camera has announced valid parameter sets.
        let mut assembler = H264Assembler::default();
        parameters(&mut assembler, 1);
        // When: An empty STAP-A precedes the actual picture.
        let empty = assembler.push(packet(3, 9000, true, &[0x78]));
        let idr = assembler.push(packet(4, 9000, true, &[0x65, 1]));
        // Then: The aggregate is ignored and the complete keyframe is available.
        assert!(empty.is_none());
        assert!(idr.unwrap().keyframe);
    }

    #[test]
    fn early_marker_discards_the_open_fragment_until_a_fresh_keyframe() {
        // Given: A camera ends a frame before its last fragment is complete.
        let mut assembler = H264Assembler::default();
        parameters(&mut assembler, 1);
        let partial = assembler.push(packet(3, 9000, true, &[0x7c, 0x85, 1]));

        // When: The late end fragment arrives on the same timestamp, followed by new video.
        let late = assembler.push(packet(4, 9000, true, &[0x7c, 0x45, 2]));
        let dependent = assembler.push(packet(5, 18000, true, &[0x61, 1]));
        let recovered = assembler.push(packet(6, 27000, true, &[0x65, 3]));

        // Then: Incomplete and dependent pictures are dropped and decoding can resume.
        assert!(partial.is_none() && late.is_none() && dependent.is_none());
        assert!(recovered.unwrap().keyframe);
    }

    #[test]
    fn mismatched_fragment_headers_require_keyframe_recovery() {
        // Given: An IDR start followed by a fragment claiming another NAL type.
        let mut assembler = H264Assembler::default();
        parameters(&mut assembler, 1);
        assembler.push(packet(3, 9000, false, &[0x7c, 0x85, 1]));
        // When: The malformed continuation and a dependent frame arrive.
        let malformed = assembler.push(packet(4, 9000, true, &[0x7c, 0x41, 2]));
        let dependent = assembler.push(packet(5, 18000, true, &[0x61, 1]));
        // Then: Neither is forwarded; a complete IDR restores decodability.
        assert!(malformed.is_none());
        assert!(dependent.is_none());
        assert!(
            assembler
                .push(packet(6, 27000, true, &[0x65, 1]))
                .unwrap()
                .keyframe
        );
    }

    #[test]
    fn keyframe_includes_cached_parameters_for_late_join() {
        // Given: Parameter sets and a fragmented IDR access unit.
        let mut assembler = H264Assembler::default();
        parameters(&mut assembler, 1);
        assert!(
            assembler
                .push(packet(3, 9000, false, &[0x7c, 0x85, 1, 2]))
                .is_none()
        );
        // When: The final contiguous fragment arrives.
        let frame = assembler
            .push(packet(4, 9000, true, &[0x7c, 0x45, 3]))
            .unwrap();
        // Then: A complete Annex B keyframe includes decoder initialization.
        assert!(frame.keyframe);
        assert_eq!(frame.timestamp, 9000);
        assert!(frame.data.ends_with(&[0, 0, 0, 1, 0x65, 1, 2, 3]));
        assert!(frame.data.starts_with(&[0, 0, 0, 1, 0x67]));
    }

    #[test]
    fn packet_loss_drops_dependents_until_complete_keyframe() {
        // Given: A missing fragment in an IDR frame.
        let mut assembler = H264Assembler::default();
        parameters(&mut assembler, 1);
        assembler.push(packet(3, 9000, false, &[0x7c, 0x85, 1]));
        // When: The end fragment arrives with a sequence gap, then a P-frame.
        assert!(
            assembler
                .push(packet(5, 9000, true, &[0x7c, 0x45, 3]))
                .is_none()
        );
        assert!(assembler.push(packet(6, 12000, true, &[0x61, 7])).is_none());
        // Then: Only the next complete IDR resumes delivery.
        assert!(
            assembler
                .push(packet(7, 15000, true, &[0x65, 8]))
                .unwrap()
                .keyframe
        );
    }

    #[test]
    fn missing_leading_idr_slice_drops_dependents_until_complete_keyframe() {
        // Given: Decoder parameters and a complete frame precede a multi-slice IDR.
        let mut assembler = H264Assembler::default();
        parameters(&mut assembler, 1);
        assert!(assembler.push(packet(3, 9000, true, &[0x61, 1])).is_some());

        // When: The leading IDR slice is lost before the new timestamp is observed.
        let partial_idr = assembler.push(packet(5, 18000, true, &[0x65, 2]));
        let dependent = assembler.push(packet(6, 27000, true, &[0x61, 3]));
        let complete_idr = assembler.push(packet(7, 36000, true, &[0x65, 4]));

        // Then: Neither damaged output nor its dependents pass; a complete IDR recovers.
        assert!(partial_idr.is_none());
        assert!(dependent.is_none());
        assert!(complete_idr.unwrap().keyframe);
        assert!(assembler.push(packet(8, 45000, true, &[0x61, 5])).is_some());
    }

    #[test]
    fn oversized_and_malformed_packets_do_not_produce_frames() {
        // Given: Invalid STAP lengths and an oversized access unit.
        let mut assembler = H264Assembler::default();
        // When: They are delivered through the private RTP input.
        assert!(
            assembler
                .push(packet(1, 0, true, &[24, 255, 255, 0]))
                .is_none()
        );
        let mut oversized = vec![1; MAX_PACKET_BYTES + 1];
        oversized[0] = 0x65;
        // Then: Neither payload is forwarded or accumulated unboundedly.
        assert!(assembler.push(packet(2, 9000, true, &oversized)).is_none());
    }

    #[test]
    fn parser_rejects_truncated_extension_and_invalid_padding() {
        // Given: RTP headers with incomplete extension or excessive padding.
        let mut header = vec![0x90, 96, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0];
        // When/Then: Parsing rejects each truncated boundary safely.
        assert!(Packet::parse(&header).is_none());
        header[0] = 0xa0;
        header.push(255);
        assert!(Packet::parse(&header).is_none());
    }

    #[test]
    fn timestamp_rollover_is_monotonic_and_old_packet_is_rejected() {
        // Given: A stream close to the RTP clock rollover.
        let mut clock = TimestampClock::default();
        let before = clock.extend(u32::MAX - 10).unwrap();
        // When: The clock wraps and an old packet arrives.
        let after = clock.extend(9).unwrap();
        // Then: Media time advances without accepting the stale packet.
        assert_eq!(after - before, 20);
        assert_eq!(clock.extend(u32::MAX - 9), None);
    }
}
