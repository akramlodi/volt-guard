# CAN message schema

This layout is VoltGuard's own. Raptee's CAN protocol is not public and nothing here describes it. The signal definitions in `configs/schema.yaml` are placeholders until confirmed.

All frames use 11-bit IDs, 8 bytes and big-endian fields. Byte 6 is a rolling sequence number shared by all frames of one snapshot. Byte 7 is CRC-8/SAE-J1850 over the ID and bytes 0-6.

| ID | Name | Bytes 0-5 |
|---|---|---|
| 0x100 | session | u16 session, u8 state (1 start, 2 end), 3 padding |
| 0x110 | pack | u16 voltage (0.1 V), i16 current (0.1 A, positive = discharge), u8 SOC (%), u8 charge status (1 charging, 3 driving or standing) |
| 0x111 | thermal | u8 max temp, u8 min temp (degC + 40), 4 padding |
| 0x120 + k | cells | three u16 cell voltages (mV), cells 3k+1 to 3k+3, 0xFFFF = unused |

One snapshot is 12 frames and is sent every 10 s of simulated time. The receiver discards a snapshot if any frame is missing or fails its CRC. There are no command messages.
