# Proposal

## Why

HomeSec already uses bundled media libraries. Requiring host FFmpeg tools during setup or shipping them in Docker can hide an incomplete native installation.

## What Changes

- Check the selected helper's protocols, linked version, build ID and compiled features before camera access.
- Remove the application dependency on media executables. Exercise the installed package with both tools absent before image publication.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `setup-configuration` covers native media prerequisites for RTSP setup and startup.

## Impact

The public `ffmpeg` check keeps its name. Operators must install a matching helper. Independent test decoders and fake camera publishers remain development tools.
