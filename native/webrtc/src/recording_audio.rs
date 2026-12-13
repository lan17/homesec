//! Bounded AAC conversion for native recording and profile trials.
use ffmpeg::{Rational, Rescale, codec, filter, frame};
use ffmpeg_next as ffmpeg;

type Result<T> = std::result::Result<T, &'static str>;

pub(crate) struct AudioConverter {
    decoder: codec::decoder::Audio,
    encoder: codec::encoder::Audio,
    graph: filter::Graph,
    filter_time_base: Rational,
    time_base: Rational,
}
impl AudioConverter {
    pub fn new(parameters: codec::Parameters, time_base: Rational) -> Result<Self> {
        if codec::decoder::find(parameters.id()).is_none() {
            return Err("local_capability_unavailable");
        }
        let mut decoder = codec::Context::from_parameters(parameters)
            .map_err(|_| "profile_validation_failed")?
            .decoder()
            .audio()
            .map_err(|_| "profile_validation_failed")?;
        decoder.set_packet_time_base(time_base);
        let codec = codec::encoder::find(codec::Id::AAC)
            .ok_or("local_capability_unavailable")?
            .audio()
            .map_err(|_| "local_capability_unavailable")?;
        let input_rate = decoder.rate();
        if input_rate == 0
            || input_rate > 192_000
            || decoder.channels() == 0
            || decoder.channels() > 8
        {
            return Err("profile_validation_failed");
        }
        let mut layout = decoder.channel_layout();
        if layout.is_empty() {
            layout = ffmpeg::ChannelLayout::default(i32::from(decoder.channels()));
            decoder.set_channel_layout(layout);
        }
        let rate = codec
            .rates()
            .and_then(|rates| rates.min_by_key(|rate| rate.abs_diff(input_rate as i32)))
            .unwrap_or(input_rate as i32);
        let encoder_clock = Rational(1, rate);
        let mut encoder = codec::Context::new_with_codec(*codec)
            .encoder()
            .audio()
            .map_err(|_| "local_capability_unavailable")?;
        encoder.set_flags(codec::flag::Flags::GLOBAL_HEADER);
        encoder.set_rate(rate);
        encoder.set_channel_layout(layout);
        encoder.set_format(
            codec
                .formats()
                .and_then(|mut formats| formats.next())
                .ok_or("local_capability_unavailable")?,
        );
        encoder.set_bit_rate(128_000);
        encoder.set_time_base(encoder_clock);
        let encoder = encoder
            .open_as(codec)
            .map_err(|_| "local_capability_unavailable")?;
        let mut graph = crate::filter_graph::single_threaded();
        let arguments = format!(
            "time_base={}/{}:sample_rate={}:sample_fmt={}:channel_layout=0x{:x}",
            time_base.numerator(),
            time_base.denominator(),
            input_rate,
            decoder.format().name(),
            layout.bits()
        );
        graph
            .add(
                &filter::find("abuffer").ok_or("local_capability_unavailable")?,
                "in",
                &arguments,
            )
            .map_err(|_| "profile_validation_failed")?;
        graph
            .add(
                &filter::find("abuffersink").ok_or("local_capability_unavailable")?,
                "out",
                "",
            )
            .map_err(|_| "profile_validation_failed")?;
        // Explicit aformat avoids obsolete buffersink AVOption setters whose
        // channel_layouts representation changed in FFmpeg 8.
        let filter = format!(
            "anull,aformat=sample_fmts={}:sample_rates={}:channel_layouts=0x{:x}",
            encoder.format().name(),
            rate,
            layout.bits()
        );
        graph
            .output("in", 0)
            .map_err(|_| "profile_validation_failed")?
            .input("out", 0)
            .map_err(|_| "profile_validation_failed")?
            .parse(&filter)
            .map_err(|_| "local_capability_unavailable")?;
        graph
            .validate()
            .map_err(|_| "local_capability_unavailable")?;
        let mut audio_output = graph.get("out").ok_or("local_capability_unavailable")?;
        let mut sink = audio_output.sink();
        sink.set_frame_size(encoder.frame_size());
        let filter_time_base = sink.time_base();
        Ok(Self {
            decoder,
            encoder,
            graph,
            filter_time_base,
            time_base: encoder_clock,
        })
    }
    pub fn parameters(&self) -> codec::Parameters {
        codec::Parameters::from(&self.encoder)
    }

    pub fn time_base(&self) -> Rational {
        self.time_base
    }

    pub fn push(
        &mut self,
        packet: &ffmpeg::Packet,
        write: &mut impl FnMut(ffmpeg::Packet) -> Result<()>,
    ) -> Result<()> {
        self.decoder
            .send_packet(packet)
            .map_err(|_| "profile_validation_failed")?;
        self.decoded(write)
    }
    fn decoded(&mut self, write: &mut impl FnMut(ffmpeg::Packet) -> Result<()>) -> Result<()> {
        for _ in 0..64 {
            let mut decoded = frame::Audio::empty();
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => {
                    let timestamp = decoded.timestamp().or(decoded.pts());
                    decoded.set_pts(timestamp);
                    self.graph
                        .get("in")
                        .ok_or("profile_validation_failed")?
                        .source()
                        .add(&decoded)
                        .map_err(|_| "profile_validation_failed")?;
                    self.filtered(write)?;
                }
                Err(error) if drained(error) => return Ok(()),
                Err(_) => return Err("profile_validation_failed"),
            }
        }
        Err("audio_sample_overflow")
    }
    fn filtered(&mut self, write: &mut impl FnMut(ffmpeg::Packet) -> Result<()>) -> Result<()> {
        for _ in 0..64 {
            let mut frame = frame::Audio::empty();
            match self
                .graph
                .get("out")
                .ok_or("profile_validation_failed")?
                .sink()
                .frame(&mut frame)
            {
                Ok(()) => {
                    let pts = frame
                        .pts()
                        .map(|pts| pts.rescale(self.filter_time_base, self.time_base));
                    frame.set_pts(pts);
                    self.encoder
                        .send_frame(&frame)
                        .map_err(|_| "profile_validation_failed")?;
                    self.encoded(write)?;
                }
                Err(error) if drained(error) => return Ok(()),
                Err(_) => return Err("profile_validation_failed"),
            }
        }
        Err("audio_sample_overflow")
    }
    fn encoded(&mut self, write: &mut impl FnMut(ffmpeg::Packet) -> Result<()>) -> Result<()> {
        for _ in 0..64 {
            let mut packet = ffmpeg::Packet::empty();
            match self.encoder.receive_packet(&mut packet) {
                Ok(()) => write(packet)?,
                Err(error) if drained(error) => return Ok(()),
                Err(_) => return Err("profile_validation_failed"),
            }
        }
        Err("audio_sample_overflow")
    }
    pub fn finish(&mut self, write: &mut impl FnMut(ffmpeg::Packet) -> Result<()>) -> Result<()> {
        self.decoder
            .send_eof()
            .map_err(|_| "profile_validation_failed")?;
        self.decoded(write)?;
        self.graph
            .get("in")
            .ok_or("profile_validation_failed")?
            .source()
            .flush()
            .map_err(|_| "profile_validation_failed")?;
        self.filtered(write)?;
        self.encoder
            .send_eof()
            .map_err(|_| "profile_validation_failed")?;
        self.encoded(write)
    }
}

fn drained(error: ffmpeg::Error) -> bool {
    error == ffmpeg::Error::Eof
        || matches!(error, ffmpeg::Error::Other { errno } if errno == ffmpeg::error::EAGAIN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resamples_pcm_to_supported_aac_rate_without_losing_the_source_clock() {
        // Given: A valid 20 kHz PCM stream measured on an independent RTP clock.
        ffmpeg::init().unwrap();
        let mut parameters = codec::Parameters::new();
        // SAFETY: This test owns the new parameter object and describes PCM mono.
        unsafe {
            let parameters = &mut *parameters.as_mut_ptr();
            parameters.codec_type = ffmpeg::ffi::AVMediaType::AVMEDIA_TYPE_AUDIO;
            parameters.codec_id = codec::Id::PCM_S16BE.into();
            parameters.sample_rate = 20_000;
            parameters.ch_layout = ffmpeg::ChannelLayout::MONO.into();
        }
        let input_clock = Rational(1, 90_000);
        let mut converter = AudioConverter::new(parameters, input_clock).unwrap();
        let mut output = Vec::new();
        let mut collect = |packet: ffmpeg::Packet| {
            output.push(packet);
            Ok(())
        };

        // When: Converting one second of source samples starting three seconds in.
        for index in 0..50 {
            let mut packet = ffmpeg::Packet::copy(&[0x12; 800]);
            let pts = 270_000 + index * 1800;
            packet.set_pts(Some(pts));
            packet.set_dts(Some(pts));
            packet.set_duration(1800);
            converter.push(&packet, &mut collect).unwrap();
        }
        converter.finish(&mut collect).unwrap();

        // Then: The encoder selects the nearest AAC rate and preserves the time origin and spacing.
        assert_eq!(converter.time_base(), Rational(1, 22_050));
        assert_eq!(output[0].pts(), Some(3 * 22_050 - 1024));
        assert!(
            output.windows(2).all(|pair| {
                pair[1].pts().unwrap() == pair[0].pts().unwrap() + pair[0].duration()
            })
        );
        assert_eq!(
            output.last().unwrap().pts().unwrap() + output.last().unwrap().duration(),
            4 * 22_050
        );
    }
}
