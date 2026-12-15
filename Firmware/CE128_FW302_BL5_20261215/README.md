# CE128 Master FW302 / BL5 — 2026-12-15

**For CE128 Master only. Do not install on CE64, Auto or Slave.**
The [WILD 3.4.2.207 release notes](../../Software/WILD_CONSOLE_3.4.2.207.md)
explain operation, bench results and limitations.

- [Fused HEX](CE128_Master_FW302_BL5_20261215_G1797376608_fused.hex): loader, application manifest, application and resident USB service. For a working BL5 logger prefer **application-only** USB DFU update from the fused HEX. Keep full-flash upgrade unchecked. Maintain power through verification; reconnect or power-cycle, then enter logger mode and verify FW302.
- [SD image](CE128_Master_FW302_BL5_20261215_G1797376608_SD.bin): application only. Use the console's firmware upload on a CE-formatted SD card, not a filesystem copy. SD image format verified offline; the physical update on the bench used USB DFU.
- [SHA-256 checksums](SHA256SUMS.txt). Generation 1797376608. No mass erase is needed. The factory image excludes the configuration sector.

FW302 fixes admission of the dual-chip impedance header and gives the final
BLE matrix row time to arrive before the test ends. Both images contain the same
application. BL5, resident USB service, normal sampling and SD streaming are unchanged.
The existing 20 kHz recording profile is an overclocked lab profile. No new
paired-device, recording endurance or electrical qualification is claimed.
