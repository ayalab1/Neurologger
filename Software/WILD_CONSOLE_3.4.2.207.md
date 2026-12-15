# WILD Console 3.4.2.207 and CE128 Master FW302

[Windows installer](WILD_console_Setup_3.4.2.207.exe) · [CE128 Master firmware](../Firmware/CE128_FW302_BL5_20261215/) · [Installer hashes](WILD_CONSOLE_3.4.2.207_PAYLOAD_VALIDATION.json)

This is a **local 1 kHz impedance test** for CE128. The installer does not flash
a logger. The previous CE64 firmware and CE128 Auto/Slave images are unchanged.

1. Install WILD 3.4.2.207 and update the CE128 Master separately to FW302.
2. Connect to an idle logger with both RHD2164s attached. Select **Impedance Test** once.
3. Allow about two minutes for the two chips. Use **Export CSV** for the per-electrode
   magnitude, signed phase and response matrices. **Continuous** requests another sweep
   only after a complete one; each creates a separate SD entry.
4. For raw SPI samples, all ranges and clipping flags, download the **[Impedance]**
   recording from SD. Check SD before repeating a test if a BLE report is incomplete.

Electrodes E0–E63 and E64–E127 belong to different chips. CSV rows identify the
driven electrode, response columns identify the measured electrodes. Cross-chip
cells are blank because these responses were not acquired.

### Validation and limits

The open-input bench sweep completed in 123.8 s with no disconnections. Across
128 magnitudes and phases and 8,192 matrix values, the 17,680 BLE bytes agreed
with the SD data at transmitted precision. All 17,538 payload sectors passed
CRC and continuity checks. The installer executable replayed all 926 notifications
and reproduced all five SD exports. The application tested on hardware differs
from FW302 only at four version-number loads.

16 selected readings clipped on open inputs; no calibrated reference load was used.
This does not establish absolute accuracy, paired logging, repeated-sweep endurance
or an installed GUI test. BLE OTA status did not respond on this bench; the update
was installed with USB DFU. Remote cloud impedance testing is not enabled.
