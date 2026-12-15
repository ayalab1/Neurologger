# Firmware releases

## CE128

[Master FW302 / BL5, 2026-12-15](CE128_FW302_BL5_20261215/) adds dual-chip impedance
testing with [WILD Console 3.4.2.207](../Software/WILD_CONSOLE_3.4.2.207.md).
Use these files only on CE128 Master hardware.

## CE64 firmware releases

Latest camera hotfix: **FM69 / Bootloader V6, 2026-10-06**.
[Download the six HW1/HW2 Auto/Master/Slave fused HEX images](V6_FM69_CAMERA_HOTFIX_20261006/).
This fixes the discard-DMA error classification and resident USB camera
preparation while preserving the FM68 recorder path. All six builds, 13
static/model gates and offline update/extraction/role checks passed. Camera
image quality, full chronology and endurance remain unqualified; see the
[release notes and limits](V6_FM69_CAMERA_HOTFIX_20261006/FM69_RELEASE_NOTES.md).
[WILD Console 3.4.2.182](../Software/README.md) bundles the matching six images.
Full fused flash is required for the resident USB camera fix; SD/BLE updates
replace only the application, not the loader or service.

Previous firmware release: **FM68 / Bootloader V6, 2026-09-30**.
[Download the six HW1/HW2 Auto/Master/Slave fused HEX images](V6_FM68_20260930/).
This packages the tested FM67 recorder baseline with a new release identifier;
sampling, buffers, SD logic and V6 loader behavior are unchanged. All six offline
package/role/memory gates pass. Fresh combined ephys/ADC/camera smoke testing
was on the matching FM67 baseline, not all six FM68 variants; see the
[release notes and remaining limits](V6_FM68_20260930/FM68_RELEASE_NOTES.md).
The WILD Console installer is unchanged by this firmware-only release.

Previous test package: **Bootloader V6 + unchanged FM67, 2026-09-16**.
[Download the six V6 fused images and installation instructions](V6_FM67_20260916/).
V6 restores startup USB detection. Physical USB testing is pending; install
using full-image SWD or full-flash USB DFU, not an app-only SD/BLE update.
Console .170 bundles the V5 images below. Select the downloaded V6 HEX
explicitly if retaining that older console.

Additional test package: [Bootloader V6 + FM66 consumable SD-stage behavior,
2026-09-19](V6_FM66_CONSUMABLE_20260919/). It is intentionally kept separate:
its bootloader consumes a successfully installed SD stage, but its application
is FM66 rather than the FM67 application above.

Previous package: **FM67 / Bootloader V5, 2026-09-14** (retained for rollback).

Download one fused HEX matching the logger's hardware pinout and intended role:

| Hardware | Automatic role | Forced Master | Forced Slave |
|---|---|---|---|
| HW1 | [Auto](CE64_V5_FM67_HW1_Auto_20260914.hex) | [Master](CE64_V5_FM67_HW1_Master_20260914.hex) | [Slave](CE64_V5_FM67_HW1_Slave_20260914.hex) |
| HW2 | [Auto](CE64_V5_FM67_HW2_Auto_20260914.hex) | [Master](CE64_V5_FM67_HW2_Master_20260914.hex) | [Slave](CE64_V5_FM67_HW2_Slave_20260914.hex) |

See [release notes and validation limits](FM67_RELEASE_NOTES.md) and
[SHA256 checksums](FM67_SHA256SUMS.txt). All six builds passed the fused-image
extraction/role and memory gates. The HW2-Master application differs from the
tested September 13 candidate only in its FM version constants.

The candidate passed separate 31-minute 20 kHz ephys-only and fs=0 recordings,
periodic directory checkpoints, reconnect/preview/Stop, disconnected status
advertisements and sampled readback. This does not certify every sample of a
complete recording, paired endurance, camera quality or all physical updates.

FM67 preserves the 64 MHz 20 kHz ephys-only policy. Its peak class is 108.8 MHz
(overclock), with the tested SD descriptor path and ordinary idle WFI restored.

## Updating

The same fused HEX is used for SD staging, BLE OTA, USB DFU or full SWD flash.
A compatible WILD Console extracts the application for SD/BLE; those paths
**do not replace the installed bootloader**. Installing/replacing the bootloader
requires full-image programming by SWD or the supported full-flash USB option.
An older installed loader retains its own update limitations.

Bootloader V5 automatically installs a valid, different staged SD application.
No intermediate `.bin` is required for current fused-HEX-aware Console workflows.
Host extraction fixtures are not a guarantee of an interrupted-device recovery.

## Downloader warning

Console 3.4.2.169 and 3.4.2.170 have a known bank-B signed-carry decoder
defect. Validation used the corrected development decoder. The .170 PC-control
hotfix does not change that decoder or certify its exports. Keep original SD
data until downloading with the corrected decoder.

Older releases remain recoverable in [legacy](legacy/), including the archived
[FM66 package and notes](legacy/FM66_20260910/). No recordings were erased or
devices flashed as part of this publication.
