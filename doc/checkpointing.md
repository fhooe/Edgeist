# Checkpointing retrained weights

Edgeist keeps the NMCF model format unchanged. Retrained weights are persisted
in a separate *checkpoint container* managed by `edgeist::CheckpointManager`
(`runtime/include/edgeist/runtime/checkpoint.hpp`). The manager talks to flash
through the chip-independent `FlashDriver` interface.

Related pages: [`on_device_training.md`](on_device_training.md) (storage backends, optimizer
state), [`distributed_protocol.md`](distributed_protocol.md) (the commit over several
nodes), [`stm32h563zi.md`](stm32h563zi.md) (the flash layout of the board),
[`memory_budget.md`](memory_budget.md) (which images fit a slot); index:
[`README.md`](README.md).

## Memory roles

| Image | Where | Written by | Purpose |
| --- | --- | --- | --- |
| NMCF fixed image | read-only flash | build | model structure and frozen parameters |
| Factory trainable image | read-only flash | build | original weights, always available |
| Checkpoint slot A / B | reserved flash sectors | `CheckpointManager` | newest and previous retrained weights |
| SRAM working copy | SRAM | training | the only image training ever modifies |

Training always runs on the SRAM copy (`SramStorage`). Flash is touched only by
`commit()`. This restores what the pre-v2 `inferenceFlash` / `inferenceSram`
split offered: the original weights stay untouched and can be restored at any
time.

A checkpoint holds the trainable image and nothing else. Parameter blocks that
the model stores as frozen stay in the model image and are read from there
(`doc/quantisation.md`, section 5), so a model whose head alone is trainable has
a checkpoint of the size of its head. A node of a cluster with a partition image
(`doc/file_format.md`, section 3.3) checkpoints the window of its layers, with
the fingerprint of its own partition image, so a checkpoint is never loaded by a
node of another partition. The trainable image may be empty (a node whose layers
train nothing): the manager then keeps generations with payloads of 0 bytes, so
that the node takes part in the two-phase commit of its cluster like the others. The optimizer state (momentum, Adam
moments, the count of optimizer steps) and the state of recurrent layers are
not saved: both start from zero after `ModelRuntime::init`
(`doc/on_device_training.md`, "Optimizers"; `doc/recurrent_layers.md`,
section 4). `doc/memory_budget.md` says which trainable images fit a slot of
the NUCLEO-H563ZI.

```cpp
edgeist::CheckpointManager checkpoints(flash_driver, factory_image, edgeist::model_fingerprint(model_image));
EDGEIST_RETURN_IF_ERROR(checkpoints.init());
EDGEIST_RETURN_IF_ERROR(checkpoints.load_latest(sram_image));   // newest valid slot, else factory
edgeist::SramStorage storage { sram_image };
// ... runtime.init(view, storage, arena, config); train ...
EDGEIST_RETURN_IF_ERROR(checkpoints.commit(sram_image));        // erase, program, verify, mark valid
```

| Call | Effect |
| --- | --- |
| `init()` | validates the flash geometry and scans both slots |
| `load_latest(dst)` | copies the newest valid checkpoint for this model into SRAM, else the factory image |
| `map_latest(view)` | same selection without a copy, for execute-in-place inference (`StorageKind::Flash`); needs a memory-mapped driver |
| `restore_factory(dst)` | copies the factory image into SRAM; flash is not modified |
| `erase_checkpoints()` | erases both slots (oldest first); afterwards `load_latest` returns the factory image |
| `commit(image)` | `prepare()` + `finalize()` |
| `prepare(image, sequence)` / `finalize()` / `discard_prepared()` | the two phases used by the distributed commit (see `doc/distributed_protocol.md`) |

To make the factory weights the newest checkpoint again without erasing
anything, call `restore_factory()` followed by `commit()`.

## Slot layout

The driver covers exactly the checkpoint region. The region is split into two
equal slots, each a whole number of erase sectors:

```text
slot_bytes     = (region sectors / 2) * sector_bytes
marker_offset  = align_up(64, program_bytes)
payload_offset = marker_offset + align_up(16, program_bytes)

+----------------------+ slot start
| header (64 bytes)    |  programmed once, right after the erase
+----------------------+ marker_offset
| commit marker (16)   |  programmed last, only after the read-back verify
+----------------------+ payload_offset
| trainable image      |  payload_bytes, padded to the program granularity
+----------------------+
| unused               |
+----------------------+ slot start + slot_bytes
```

Header, marker and payload each start on a program-unit boundary, so every
program unit is written at most once between two erases. This is required by
flash with ECC per program word (on the STM32H5 the program unit is the
128-bit quad-word).

All integers are little-endian.

### Header (64 bytes)

| Offset | Size | Field | Value |
| --- | --- | --- | --- |
| 0 | 4 | magic | `0x50434745` (`"EGCP"`) |
| 4 | 2 | format version | `1` |
| 6 | 2 | header size | `64` |
| 8 | 4 | sequence | monotonic commit counter, never `0` |
| 12 | 4 | payload length | bytes of the trainable image |
| 16 | 4 | payload CRC32 | IEEE 802.3 CRC of the payload |
| 20 | 4 | model fingerprint | CRC32 of the NMCF fixed image |
| 24 | 4 | payload offset | from the slot start |
| 28 | 4 | marker offset | from the slot start |
| 32 | 28 | reserved | `0` |
| 60 | 4 | header CRC32 | CRC of bytes 0..59 |

### Commit marker (16 bytes)

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | `0x4B4F4745` (`"EGOK"`) |
| 4 | 4 | sequence (copy) |
| 8 | 4 | header CRC32 (copy) |
| 12 | 4 | bitwise complement of the sequence |

## Commit sequence

1. Pick the slot that does not hold the newest valid checkpoint.
2. Erase the sectors the image needs (always including the first sector, which
   holds header and marker).
3. Program the header, then the payload.
4. Read header and payload back and compare them byte by byte with the data
   that was written (`ChecksumMismatch` on a difference).
5. Program the commit marker and read it back.

Only step 5 makes the slot valid. Until then `load_latest()` keeps returning the
previous checkpoint.

## Recovery rules

`init()` classifies each slot:

| State | Condition |
| --- | --- |
| *valid* | header CRC, magic, version, fingerprint, payload length and offsets match; payload CRC matches; marker complete |
| *prepared* | as above, but the marker block is still fully erased |
| *invalid* | anything else, including a partially written marker and a header, marker or payload the driver cannot read |

- `load_latest()` uses the *valid* slot with the highest sequence. It re-checks
  the payload CRC on the copy and falls back to the other slot and then to the
  factory image, so flash that degraded after boot is caught as well.
- A checkpoint written for another model (different fingerprint) or another
  trainable-image size is ignored, never loaded.
- A *prepared* slot is reported through `prepared_sequence()`. A single device
  ignores it (the next `commit()` erases it). The distributed two-phase commit
  uses it to roll a half-finished commit forward or to abort it.
- A power cut at any point of a commit therefore leaves either the previous
  checkpoint or the new one. `tests/test_checkpoint.cpp` checks this by cutting
  power after every single erased or programmed byte of a commit, for several
  geometries.
- A read error from the driver is not an error of `init()` or `load_latest()`.
  Flash with ECC per program word reports a word whose programming was cut off
  as unreadable; the slot is then treated as invalid and becomes usable again
  when the next commit erases it
  (`test_unreadable_flash_words_do_not_block_recovery`).

Sequence numbers are 32-bit and only grow; they would wrap after about four
billion commits, far beyond flash endurance.

## Wear considerations

- Every commit erases one slot, so the two slots alternate and each sector sees
  half of the commits. Only the sectors covered by header, marker and image are
  erased, not the whole slot.
- The region survives twice as many commits as the erase/program cycles the
  flash is rated for per sector; take that rating from the data sheet of the
  part. Commit after a training round or on request, not after every
  micro-batch.
- Size the slots for the trainable image plus `payload_offset`. Larger slots do
  not wear faster, they only reserve more flash.
- `erase_checkpoints()` costs one erase per slot; `restore_factory()` costs
  none.

## `TrainingConfig::trainable_storage`

| Kind | Meaning | Checked by `ModelRuntime::init` | `MemoryReport::trainable_sram_bytes` |
| --- | --- | --- | --- |
| `Sram` (default) | writable SRAM working copy from `load_latest()` | training modes need a writable backend (`StorageError` otherwise) | size of the trainable image |
| `Flash` | read-only image used in place: factory image or `map_latest()` | training modes are rejected with `InvalidArgument` | `0` |
| `External` | writable memory outside the internal SRAM budget | training modes need a writable backend | `0` |

`total_peak_sram_bytes` keeps its earlier meaning and does not include the
working copy; add `trainable_sram_bytes` for the complete SRAM budget.

## Drivers

| Driver | Location | Notes |
| --- | --- | --- |
| `SimulatedFlashDriver` | `runtime/` | RAM-backed, enforces sector erase, program granularity and program-once semantics; injects power loss with `arm_power_loss(bytes)` / `power_cycle()`; counts erases per sector |
| `Stm32H5FlashDriver` | `platform/stm32h5/` | STM32H5 internal flash through the ST HAL: 8 KiB sectors, 16-byte program unit, memory mapped (`mapped()` works). See below and `doc/stm32h563zi.md` |
| `Stm32F7FlashDriver`, `Stm32F2FlashDriver` | `platform/stm32f7/`, `platform/stm32f2/` | internal flash of the STM32F76x/F77x and the STM32F2 through the ST HAL: the sector map is read from the chip, the region must consist of sectors of one size (in one bank on the F7); 4-byte program unit; no ECC |
| `McxnFlashDriver` | `platform/mcxn/` | internal flash of the NXP MCX N94x: 8 KiB sectors erased through the boot ROM, 16-byte phrases programmed through the FMU; a multi-bit ECC error on a read is a bus fault there, which the driver turns into a failed `read()`; `mapped()` returns `nullptr` |
| `XspiNorFlashDriver` | `platform/stm32n6/` | external octal NOR flash of the NUCLEO-N657X0-Q: 4 KiB sectors, 16-byte program unit, read through the board in indirect mode (`mapped()` returns `nullptr`) |
| `QspiNorFlashDriver` | `platform/psoc_edge/` | external QSPI NOR flash of the PSOC Edge E84 AI Kit: 256 KiB sectors, 16-byte program unit, memory mapped |
| `Esp32FlashDriver`, `Esp8266FlashDriver` | `platform/esp32/`, `platform/esp8266/` | a data partition of the SPI flash through the SDK's flash API: 4 KiB sectors, 4-byte program unit; on the ESP32 read in place through the cache mapping, on the ESP8266 read with `spi_flash_read()` |
| `Bl616FlashDriver` | `platform/bl616/` | SPI NOR flash of the Bouffalo BL616: 4 KiB sectors, 4-byte program unit, read in place in the XIP window; erase and program run from RAM with the interrupts off |
| `LinuxFlashDriver` | `platform/linux/` | a file that behaves like NOR flash (4 KiB sectors, programming only clears bits), mapped read-only for reading in place; every erase and program is on the storage device before it returns |

The headers of the drivers say what was found on each chip. The flashes without ECC (all
but the STM32H5 and the MCX N94x) recognise a commit that was cut off by its CRC alone.

A new board needs a `FlashDriver` with four functions: `geometry()`, `erase()`,
`program()` and `read()`; `mapped()` is optional. Program granularity must be a
power of two up to 64 bytes and divide the sector size.

### STM32H5 internal flash

`Stm32H5FlashDriver::init(region_start, region_bytes)` takes the region the
board's linker script reserves for the two slots. Everything else comes from
the device header and HAL of the board project, not from constants in the
driver:

| Property | Source | STM32H563 |
| --- | --- | --- |
| sector (erase unit) | `FLASH_SECTOR_SIZE` | `0x2000` = 8 KiB |
| sectors per bank | `FLASH_SECTOR_NB` | 128 |
| bank size | `FLASH_BANK_SIZE` (half of the size the chip reports) | 1 MiB |
| program unit | `FLASH_TYPEPROGRAM_QUADWORD` of `HAL_FLASH_Program()` | 128 bit = 16 bytes |

Behaviour that matters for checkpoints:

- **Erase** is issued per bank (`HAL_FLASHEx_Erase` takes a bank and a sector
  range), so a region may cross the bank boundary. With the `SWAP_BANK` option
  bit set the bank numbers are exchanged.
- **Program** writes whole quad-words from an aligned copy; offset and length
  must be multiples of 16 bytes (`InvalidArgument` otherwise). A quad-word is
  never programmed twice between erases, which the slot layout guarantees.
- **Cache.** The instruction cache also serves data reads from flash, so the
  driver invalidates it after every erase and program; otherwise the read-back
  that precedes the commit marker could be answered from stale cache content.
- **ECC.** A quad-word whose programming was cut off by a power loss can read
  back with a double ECC error, which the STM32H5 reports as an NMI. The board
  must call `stm32h5_flash_nmi_handler()` from `NMI_Handler()`: it clears the
  flag, counts the event (`ecc_errors()`) and returns, the affected `read()`
  reports `StorageError`, and the slot is rejected like any other damaged
  slot. Without the hook such a read would end in the default NMI handler on
  every boot.
- The address arithmetic (`flash_layout.hpp`) is tested on the host with the
  STM32H563 values (`tests/test_stm32h5_flash_layout.cpp`); the HAL calls are
  only exercised on a board.
