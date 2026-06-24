# Feishu Meeting Realtime Protocols

`frontier.proto` describes the outer ByteView Frontier frame. The WebSocket
must send binary frames with:

- `service = 33555721`
- `method = 1`
- `payload_encoding = "binary"`
- `payload_type = "application/x-protobuf"`
- `frame_type = 0`

`feishu_realtime.proto` describes the inner `meeting_realtime.v1` events used by
the meeting audio bridge. Audio is PCM `s16le`, mono, 24000 Hz.

The Python client builds equivalent `google.protobuf` descriptors at runtime, so
the app can run without checked-in protoc output.
