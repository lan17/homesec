//! Per-motion-session history of the original compressed recording packets.
//! The input thread only retains references. The recorder validates and drains
//! the prefix outside the hub lock while new packets enter its normal queue.

use super::{Packet, RecordingAudioMode, Result, StreamConfig, Track};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

const MAX_SECONDS: f64 = 5.0;
const KEYFRAME_MARGIN: Duration = Duration::from_secs(5);
const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_PACKETS: usize = 2048;

#[derive(Clone)]
struct Group {
    start: (SystemTime, Instant),
    packets: Vec<Packet>,
    bytes: usize,
}

pub(super) struct History {
    window: Duration,
    audio: bool,
    groups: VecDeque<Group>,
    bytes: usize,
    count: usize,
}

impl History {
    pub(super) fn new(seconds: f64, audio: Option<RecordingAudioMode>) -> Result<Option<Self>> {
        if !(0.0..=MAX_SECONDS).contains(&seconds) {
            return Err("invalid_motion_config");
        }
        Ok((seconds > 0.0).then(|| Self {
            window: Duration::from_secs_f64(seconds),
            audio: audio == Some(RecordingAudioMode::Copy),
            groups: VecDeque::new(),
            bytes: 0,
            count: 0,
        }))
    }

    pub(super) fn accepts(&self, track: Track) -> bool {
        track == Track::Video || self.audio
    }

    pub(super) fn push(&mut self, track: Track, packet: &Arc<ffmpeg_next::Packet>, now: Instant) {
        if track == Track::Video && packet.is_key() {
            self.groups.push_back(Group {
                start: (SystemTime::now(), now),
                packets: Vec::new(),
                bytes: 0,
            });
        }
        if let Some(group) = self.groups.back_mut() {
            group.bytes += packet.size();
            self.bytes += packet.size();
            self.count += 1;
            group.packets.push(Packet {
                track,
                packet: Arc::clone(packet),
            });
        }
        self.trim(now);
    }

    fn trim(&mut self, now: Instant) {
        // Keep the IDR immediately before the cutoff. If one GOP exceeds any
        // hard bound, drop it whole and resume retention at the next IDR.
        while let Some(first) = self.groups.front() {
            if self.bytes <= MAX_BYTES
                && self.count <= MAX_PACKETS
                && now.duration_since(first.start.1) <= self.window + KEYFRAME_MARGIN
                && self
                    .groups
                    .get(1)
                    .is_none_or(|g| now.duration_since(g.start.1) < self.window)
            {
                break;
            }
            self.bytes -= first.bytes;
            self.count -= first.packets.len();
            self.groups.pop_front();
        }
    }

    pub(super) fn snapshot(&mut self, now: Instant) -> Replay {
        self.trim(now);
        // Keep the window for closely spaced events. Only packet references
        // are cloned, so overlapping clips share compressed payloads.
        Replay(self.groups.clone())
    }
}

#[derive(Default)]
pub(super) struct Replay(VecDeque<Group>);

impl Replay {
    pub(super) fn start(&self) -> Option<(SystemTime, Instant)> {
        self.0.front().map(|group| group.start)
    }

    // Work backwards from the first live timestamps. A camera clock reset
    // invalidates the older timeline, including a GOP straddling the reset.
    pub(super) fn validate(&mut self, video: &StreamConfig, live: &VecDeque<Packet>) {
        let first_dts = |track| {
            live.iter()
                .find(|p| p.track == track)
                .and_then(|p| p.packet.dts())
        };
        let mut video_dts = first_dts(Track::Video);
        let mut audio_dts = first_dts(Track::Audio);
        for (index, group) in self.0.iter().enumerate().rev() {
            for item in group.packets.iter().rev() {
                let packet = &item.packet;
                let next = match item.track {
                    Track::Video => &mut video_dts,
                    Track::Audio => &mut audio_dts,
                };
                if packet.duration() <= 0
                    || !matches!((packet.dts(), packet.pts()), (Some(dts), Some(pts)) if pts >= dts)
                    || next.is_some_and(|later| packet.dts() >= Some(later))
                    || (item.track == Track::Video && !video.accepts_buffered_video(packet))
                {
                    self.0.drain(..=index);
                    return;
                }
                *next = packet.dts();
            }
        }
    }

    pub(super) fn into_packets(self) -> impl Iterator<Item = Packet> {
        self.0.into_iter().flat_map(|group| group.packets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ffmpeg_next::{Packet as Encoded, codec::packet::Flags, format};

    fn packet(keyframe: bool, size: usize) -> Arc<Encoded> {
        let mut packet = Encoded::new(size);
        if keyframe {
            packet.set_flags(Flags::KEY);
        }
        Arc::new(packet)
    }

    #[test]
    fn snapshot_keeps_only_the_keyframe_group_needed_before_the_cutoff() {
        // Given: Keyframes two seconds apart and a five-second target.
        let mut history = History::new(5.0, None).unwrap().unwrap();
        let now = Instant::now();
        let key = packet(true, 1);
        for seconds in [0, 2, 4, 6, 8] {
            history.push(Track::Video, &key, now + Duration::from_secs(seconds));
        }

        // When: The cutoff lands at three seconds, between keyframes.
        let trigger = now + Duration::from_secs(8);
        let replay = history.snapshot(trigger);

        // Then: Both this event and one shortly afterwards have a full lead-in.
        assert_eq!(replay.start().unwrap().1, now + Duration::from_secs(2));
        assert_eq!(replay.into_packets().count(), 4);
        let second = history.snapshot(trigger + Duration::from_millis(500));
        assert_eq!(second.start().unwrap().1, now + Duration::from_secs(2));
    }

    #[test]
    fn expired_or_oversize_history_resumes_only_at_the_next_keyframe() {
        // Given: Each bound is exceeded independently, within a single GOP.
        for (size, count, age) in [(1, 1, 11), (1, MAX_PACKETS, 0), (1024 * 1024, 16, 0)] {
            let mut history = History::new(5.0, None).unwrap().unwrap();
            let now = Instant::now();
            let key = packet(true, 1);
            let delta = packet(false, size);
            history.push(Track::Video, &key, now);
            for _ in 0..count {
                history.push(Track::Video, &delta, now);
            }

            // When: Another non-keyframe arrives after the eviction.
            let later = now + Duration::from_secs(age);
            history.push(Track::Video, &delta, later);

            // Then: A trigger falls back to live until a fresh IDR arrives.
            assert!(history.snapshot(later).start().is_none());
            history.push(Track::Video, &key, later);
            assert_eq!(history.snapshot(later).into_packets().count(), 1);
        }
    }

    #[test]
    fn broken_history_cannot_poison_a_later_decodable_start() {
        // Given: A real H.264 IDR and its stream metadata.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/recording/h264-aac-bframes.mp4");
        let mut input = format::input(&path).unwrap();
        let (stream, key) = input
            .packets()
            .find(|(s, p)| s.parameters().id() == ffmpeg_next::codec::Id::H264 && p.is_key())
            .unwrap();
        let video = StreamConfig::copy(stream.parameters(), stream.time_base()).unwrap();
        let now = Instant::now();
        let next = now + Duration::from_secs(1);

        for damaged in [false, true] {
            let mut history = History::new(5.0, None).unwrap().unwrap();
            let mut bad = if damaged {
                Encoded::copy(&[0, 0, 0, 0])
            } else {
                key.clone()
            };
            bad.set_flags(Flags::KEY);
            let timestamp = if damaged { 0 } else { 2 };
            bad.set_pts(Some(timestamp));
            bad.set_dts(Some(timestamp));
            bad.set_duration(1);

            // When: A damaged IDR or a clock reset precedes a valid keyframe.
            let bad = Arc::new(bad);
            history.push(Track::Video, &bad, now);
            let mut good = key.clone();
            good.set_dts(Some(1));
            good.set_pts(Some(1));
            history.push(Track::Video, &Arc::new(good), next);
            let mut replay = history.snapshot(next);
            replay.validate(&video, &VecDeque::new());

            // Then: Only the fresh keyframe is eligible for the writer.
            assert_eq!(replay.start().unwrap().1, next);
            assert_eq!(replay.into_packets().count(), 1);
        }
    }
}
