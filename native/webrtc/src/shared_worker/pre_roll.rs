//! Per-motion-session history of the original compressed recording packets.
//! The input thread only retains references. The recorder validates and drains
//! the prefix outside the hub lock while new packets enter its normal queue.

use super::{
    DtsPolicy, Failure, MAX_PACKET_BYTES, MAX_PROBE_PACKETS, Metadata, Packet, RecordingAudioMode,
    Result, StreamConfig, Track, failure_code, receive,
};
use ffmpeg_next::Rescale;
use std::collections::VecDeque;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::{Duration, Instant, SystemTime};

const MAX_WINDOW: Duration = Duration::from_secs(5);
const KEYFRAME_MARGIN: Duration = Duration::from_secs(5);
const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_PACKETS: usize = 2048;
// A single AAC-LC packet at the lowest supported rate spans 1024 / 7350 s.
// Allow one such interval plus jitter, bounded by the startup budget below.
const MIN_JOIN_WAIT: Duration = Duration::from_millis(200);

fn packet_wait(packet: &Packet, time_base: ffmpeg_next::Rational) -> Duration {
    if time_base.numerator() <= 0 || time_base.denominator() <= 0 {
        return MIN_JOIN_WAIT;
    }
    let ms = packet.packet.duration().rescale(time_base, (1, 1000));
    let interval = Duration::from_millis(ms.max(0) as u64);
    MIN_JOIN_WAIT.max(interval + interval / 2)
}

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
        if !(0.0..=MAX_WINDOW.as_secs_f64()).contains(&seconds) {
            return Err("invalid_motion_config");
        }
        Ok((seconds > 0.0).then(|| Self {
            window: Duration::from_secs_f64(seconds),
            // Buffer the source packets. One converter per clip processes
            // the prefix and the live queue without restarting the encoder.
            audio: matches!(
                audio,
                Some(RecordingAudioMode::Copy | RecordingAudioMode::Aac)
            ),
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

    fn last_packet(&self, track: Track) -> Option<&Packet> {
        self.0
            .iter()
            .flat_map(|g| &g.packets)
            .rev()
            .find(|p| p.track == track)
    }

    /// Establish both live clocks before writing history. No camera lock is
    /// held here, and the pending packets keep their original demux order.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn join(
        &mut self,
        video: &StreamConfig,
        metadata: &Metadata,
        packets: &mpsc::Receiver<Packet>,
        deadline: Instant,
        failure: &Failure,
        stop: &AtomicBool,
        dts_policy: DtsPolicy,
    ) -> Result<VecDeque<Packet>> {
        let mut pending = VecDeque::new();
        if self.0.is_empty() {
            return Ok(pending);
        }
        let last_audio = self.last_packet(Track::Audio);
        let mut needs_audio = last_audio.is_some();
        let mut needs_video = true;
        let mut join_deadline = None;
        let mut bytes = 0;
        loop {
            if let Some(code) = failure_code(failure) {
                return Err(code);
            }
            let now = Instant::now();
            if stop.load(Ordering::Acquire) || now >= deadline {
                return Err("recording_keyframe_timeout");
            }
            if join_deadline.is_some_and(|until| now >= until) {
                break;
            }
            let packet = match receive(packets, stop) {
                Ok(Some(packet)) => packet,
                Ok(None) => continue,
                // The input ended after live video arrived. Validate what we have.
                Err(_) if join_deadline.is_some() => break,
                Err(code) => return Err(code),
            };
            if packet.track == Track::Audio {
                needs_audio = false;
            } else if join_deadline.is_none() {
                // A tie at the join needs one more video timestamp to prove
                // the repair fits. Slow pictures may take longer than audio.
                needs_video = dts_policy == DtsPolicy::CompatibleStream
                    && self
                        .last_packet(Track::Video)
                        .is_some_and(|last| last.packet.dts() == packet.packet.dts());
                let mut wait = MIN_JOIN_WAIT;
                if needs_video {
                    wait = packet_wait(&packet, metadata.video.time_base);
                }
                if needs_audio && let Some((last, track)) = last_audio.zip(metadata.audio.as_ref())
                {
                    wait = wait.max(packet_wait(last, track.time_base));
                }
                let arrived = Instant::now();
                let remaining = deadline.saturating_duration_since(arrived);
                join_deadline = Some(arrived + wait.min(remaining / 2));
            } else {
                needs_video = false;
            }
            bytes += packet.packet.size();
            pending.push_back(packet);
            if !needs_video && !needs_audio {
                break;
            }
            if pending.len() >= MAX_PROBE_PACKETS || bytes >= MAX_PACKET_BYTES {
                if join_deadline.is_none() {
                    // Excess audio without video. Wait for a new live IDR.
                    self.0.clear();
                    pending.clear();
                    return Ok(pending);
                }
                break;
            }
        }
        if needs_video {
            // The next timestamp never confirmed the tie. Keep the live IDR.
            self.0.clear();
        } else if needs_audio {
            // There is no live timestamp against which to check the old audio.
            // Video remains independently usable, including its original IDR.
            for group in &mut self.0 {
                group.packets.retain(|item| item.track == Track::Video);
            }
        }
        self.validate(video, metadata, &mut pending, dts_policy);
        Ok(pending)
    }

    // Work backwards from the first live timestamps. A camera clock reset
    // invalidates the older timeline, including a GOP straddling the reset.
    fn validate(
        &mut self,
        video: &StreamConfig,
        metadata: &Metadata,
        live: &mut VecDeque<Packet>,
        dts_policy: DtsPolicy,
    ) {
        // A single gap longer than the entire history budget cannot belong
        // to a continuous lead-in. Compare in each track's own clock.
        let max_gap = (MAX_WINDOW + KEYFRAME_MARGIN).as_secs() as i64;
        let video_limit = max_gap.rescale((1, 1), metadata.video.time_base);
        let audio_limit = metadata
            .audio
            .as_ref()
            .filter(|audio| audio.time_base.numerator() > 0 && audio.time_base.denominator() > 0)
            .map_or(0, |audio| max_gap.rescale((1, 1), audio.time_base));
        let mut video_dts = None;
        let mut following_video_dts: Option<i64> = None;
        let mut audio_dts = None;
        let mut valid = |item: &Packet, require_picture: bool| {
            let packet = &item.packet;
            let (Some(dts), Some(pts)) = (packet.dts(), packet.pts()) else {
                return false;
            };
            let (next, limit, allow_tie) = match item.track {
                Track::Video => {
                    // The compatible writer can advance one repeated video DTS by a tick.
                    // A third equal tick, a rewind or a collision still breaks history.
                    let following = std::mem::replace(&mut following_video_dts, video_dts);
                    let allow_tie = dts_policy == DtsPolicy::CompatibleStream
                        && following.is_none_or(|after| after.saturating_sub(dts) > 1);
                    (&mut video_dts, video_limit, allow_tie)
                }
                Track::Audio => (&mut audio_dts, audio_limit, false),
            };
            packet.duration() > 0
                && pts >= dts
                && next.replace(dts).is_none_or(|later| {
                    (allow_tie && later == dts) || (1..=limit).contains(&later.saturating_sub(dts))
                })
                && (item.track != Track::Video
                    || video.accepts_buffered_video(packet, require_picture))
        };
        // A bad audio packet can precede or follow the first live IDR.
        // Avoid sacrificing that IDR when falling back to live video.
        for index in (0..live.len()).rev() {
            if valid(&live[index], true) {
                continue;
            }
            self.0.clear();
            if live[index].track == Track::Audio {
                live.remove(index);
            } else {
                live.drain(..=index);
                return;
            }
        }
        if let Some(index) = self
            .0
            .iter()
            .rposition(|group| !group.packets.iter().rev().all(|item| valid(item, false)))
        {
            self.0.drain(..=index);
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

    fn h264_keyframe() -> (StreamConfig, Metadata, Encoded) {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/recording/h264-aac-bframes.mp4");
        let mut input = format::input(&path).unwrap();
        let (stream, key) = input
            .packets()
            .find(|(s, p)| s.parameters().id() == ffmpeg_next::codec::Id::H264 && p.is_key())
            .unwrap();
        let video = StreamConfig::copy(stream.parameters(), stream.time_base()).unwrap();
        let track = |s: ffmpeg_next::Stream<'_>| crate::camera_input::TrackInfo {
            parameters: s.parameters().clone(),
            time_base: s.time_base(),
        };
        let metadata = Metadata {
            video: track(stream),
            audio: input
                .streams()
                .best(ffmpeg_next::media::Type::Audio)
                .map(track),
        };
        (video, metadata, key)
    }

    #[test]
    fn only_a_valid_live_picture_can_continue_a_buffered_clip() {
        // Given: Decodable history and AVCC packets with invalid framing, no picture or no duration.
        let (video, metadata, key) = h264_keyframe();
        let now = Instant::now();
        let mut history = History::new(5.0, None).unwrap().unwrap();
        history.push(Track::Video, &Arc::new(key), now);
        for (data, duration) in [
            ([0, 0, 0, 9, 0x41, 0x80], 1),
            ([0, 0, 0, 2, 0x09, 0xf0], 1),
            ([0, 0, 0, 2, 0x41, 0x80], 1),
            ([0, 0, 0, 2, 0x41, 0x80], 0),
        ] {
            let mut packet = Encoded::copy(&data);
            packet.set_dts(Some(1000));
            packet.set_pts(Some(1000));
            packet.set_duration(duration);
            let mut live = VecDeque::from([Packet {
                track: Track::Video,
                packet: Arc::new(packet),
            }]);

            // When: The unusable video packet is first in the live queue.
            let mut replay = history.snapshot(now);
            replay.validate(&video, &metadata, &mut live, DtsPolicy::Strict);

            // Then: Startup waits for a new live keyframe without writing a stale prefix.
            assert!(replay.start().is_none(), "{data:?}");
            assert!(live.is_empty());
        }
    }

    #[test]
    fn invalid_audio_preserves_the_first_live_keyframe() {
        // Given: Untimed audio immediately before or after a fresh live IDR.
        let (video, metadata, mut key) = h264_keyframe();
        let now = Instant::now();
        let mut history = History::new(5.0, Some(RecordingAudioMode::Copy))
            .unwrap()
            .unwrap();
        history.push(Track::Video, &Arc::new(key.clone()), now);
        key.set_pts(Some(1000));
        key.set_dts(Some(1000));
        let audio = Packet {
            track: Track::Audio,
            packet: packet(false, 1),
        };
        let picture = Packet {
            track: Track::Video,
            packet: Arc::new(key),
        };
        for mut live in [
            VecDeque::from([audio.clone(), audio.clone(), picture.clone()]),
            VecDeque::from([picture, audio]),
        ] {
            // When: The writer checks the join.
            let mut replay = history.snapshot(now);
            replay.validate(&video, &metadata, &mut live, DtsPolicy::Strict);

            // Then: The invalid audio cannot poison an independent live start.
            assert!(replay.start().is_none());
            assert_eq!(live.len(), 1);
            assert!(live[0].packet.is_key());
        }
    }

    #[test]
    fn only_an_isolated_video_tie_can_survive_compatible_replay() {
        // Given: Each timestamp starts a decodable keyframe group.
        let (video, metadata, mut key) = h264_keyframe();
        let now = Instant::now();
        for (policy, times, expected) in [
            (DtsPolicy::CompatibleStream, [10, 10, 20], 3),
            (DtsPolicy::Strict, [10, 10, 20], 2),
            (DtsPolicy::CompatibleStream, [10, 10, 10], 2),
            (DtsPolicy::CompatibleStream, [10, 10, 11], 2),
            (DtsPolicy::CompatibleStream, [10, 9, 20], 2),
        ] {
            let mut history = History::new(5.0, None).unwrap().unwrap();
            for tick in times {
                key.set_dts(Some(tick));
                key.set_pts(Some(tick));
                history.push(Track::Video, &Arc::new(key.clone()), now);
            }

            // When: Replay selects a continuous suffix for this writer.
            let mut replay = history.snapshot(now);
            replay.validate(&video, &metadata, &mut VecDeque::new(), policy);

            // Then: An unrepairable step discards only the older timeline.
            assert_eq!(replay.into_packets().count(), expected, "{times:?}");
        }
    }

    #[test]
    fn video_tie_at_the_live_join_requires_room_for_the_repair() {
        // Given: The first live IDR repeats the final buffered timestamp.
        let (video, metadata, mut key) = h264_keyframe();
        key.set_dts(Some(10));
        key.set_pts(Some(10));
        let now = Instant::now();
        let mut history = History::new(5.0, None).unwrap().unwrap();
        history.push(Track::Video, &Arc::new(key.clone()), now);
        for following in [Some(10), Some(11), Some(12), None] {
            let (tx, rx) = mpsc::sync_channel(2);
            for tick in [Some(10), following].into_iter().flatten() {
                key.set_dts(Some(tick));
                key.set_pts(Some(tick));
                tx.send(Packet {
                    track: Track::Video,
                    packet: Arc::new(key.clone()),
                })
                .unwrap();
            }
            drop(tx);

            // When: A compatible writer joins the live input.
            let mut replay = history.snapshot(now);
            let live = replay
                .join(
                    &video,
                    &metadata,
                    &rx,
                    Instant::now() + Duration::from_secs(2),
                    &Failure::default(),
                    &AtomicBool::new(false),
                    DtsPolicy::CompatibleStream,
                )
                .unwrap();

            // Then: Keep the live IDR even if the old timeline cannot be used.
            assert_eq!(
                replay.start().is_some(),
                following == Some(12),
                "{following:?}"
            );
            assert_eq!(live.front().unwrap().packet.dts(), Some(10));
            assert_eq!(live.len(), 1 + usize::from(following.is_some()));
        }
    }

    #[test]
    fn a_video_tie_waits_for_the_next_slow_picture_even_when_audio_arrives_first() {
        // Given: A 4 fps camera with 20 ms G.711 packets and a repeated video DTS.
        let (video, mut metadata, mut key) = h264_keyframe();
        metadata.audio.as_mut().unwrap().time_base = (1, 8000).into();
        let frame = 1_i64.rescale((1, 4), metadata.video.time_base);
        key.set_dts(Some(0));
        key.set_pts(Some(0));
        key.set_duration(frame);
        let mut audio = Encoded::new(160);
        audio.set_dts(Some(0));
        audio.set_pts(Some(0));
        audio.set_duration(160);
        let now = Instant::now();
        let mut history = History::new(5.0, Some(RecordingAudioMode::Aac))
            .unwrap()
            .unwrap();
        history.push(Track::Video, &Arc::new(key.clone()), now);
        history.push(Track::Audio, &Arc::new(audio.clone()), now);

        // When: Live audio and the tied picture arrive before the next 250 ms frame.
        let (tx, rx) = mpsc::sync_channel(3);
        audio.set_dts(Some(160));
        audio.set_pts(Some(160));
        tx.send(Packet {
            track: Track::Audio,
            packet: Arc::new(audio),
        })
        .unwrap();
        tx.send(Packet {
            track: Track::Video,
            packet: Arc::new(key.clone()),
        })
        .unwrap();
        let producer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(250));
            key.set_dts(Some(2 * frame));
            key.set_pts(Some(2 * frame));
            tx.send(Packet {
                track: Track::Video,
                packet: Arc::new(key),
            })
            .unwrap();
        });
        let mut replay = history.snapshot(now);
        let live = replay
            .join(
                &video,
                &metadata,
                &rx,
                Instant::now() + Duration::from_secs(2),
                &Failure::default(),
                &AtomicBool::new(false),
                DtsPolicy::CompatibleStream,
            )
            .unwrap();
        producer.join().unwrap();

        // Then: The isolated tie is repairable and both buffered tracks survive.
        assert_eq!(replay.into_packets().count(), 2);
        assert_eq!(live.len(), 3);
    }

    #[test]
    fn slow_source_packets_keep_audio_history_while_silence_preserves_only_video() {
        // Given: An 8 kHz source with 128 ms AAC or 256 ms G.711 packets.
        for (mode, samples) in [
            (RecordingAudioMode::Copy, 1024),
            (RecordingAudioMode::Aac, 2048),
        ] {
            let (video, mut metadata, mut key) = h264_keyframe();
            metadata.audio.as_mut().unwrap().time_base = (1, 8000).into();
            let now = Instant::now();
            let mut history = History::new(5.0, Some(mode)).unwrap().unwrap();
            history.push(Track::Video, &Arc::new(key.clone()), now);
            let mut audio = Encoded::new(1);
            audio.set_pts(Some(0));
            audio.set_dts(Some(0));
            audio.set_duration(samples);
            history.push(Track::Audio, &Arc::new(audio.clone()), now);
            audio.set_pts(Some(samples));
            audio.set_dts(Some(samples));
            key.set_pts(Some(1000));
            key.set_dts(Some(1000));
            let picture = Packet {
                track: Track::Video,
                packet: Arc::new(key),
            };

            for silent in [false, true] {
                // When: The next packet follows video by one source interval or never arrives.
                let (tx, rx) = mpsc::sync_channel(1);
                tx.send(picture.clone()).unwrap();
                let sender = tx.clone();
                let next = Packet {
                    track: Track::Audio,
                    packet: Arc::new(audio.clone()),
                };
                let producer = std::thread::spawn(move || {
                    if !silent {
                        std::thread::sleep(Duration::from_millis(samples as u64 / 8));
                        sender.send(next).unwrap();
                    }
                });
                let mut replay = history.snapshot(now);
                let live = replay
                    .join(
                        &video,
                        &metadata,
                        &rx,
                        Instant::now() + Duration::from_secs(2),
                        &Failure::default(),
                        &AtomicBool::new(false),
                        DtsPolicy::Strict,
                    )
                    .unwrap();
                producer.join().unwrap();

                // Then: The recorder always keeps video and drops only unverified audio.
                let expected = if silent {
                    vec![Track::Video]
                } else {
                    vec![Track::Video, Track::Audio]
                };
                assert_eq!(
                    replay.into_packets().map(|p| p.track).collect::<Vec<_>>(),
                    expected
                );
                assert_eq!(
                    live.into_iter().map(|p| p.track).collect::<Vec<_>>(),
                    expected
                );
            }
        }
    }

    #[test]
    fn broken_history_cannot_poison_a_later_decodable_start() {
        // Given: A real H.264 IDR and its stream metadata.
        let (video, metadata, key) = h264_keyframe();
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
            replay.validate(&video, &metadata, &mut VecDeque::new(), DtsPolicy::Strict);

            // Then: Only the fresh keyframe is eligible for the writer.
            assert_eq!(replay.start().unwrap().1, next);
            assert_eq!(replay.into_packets().count(), 1);
        }
    }
}
