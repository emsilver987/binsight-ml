# BinSight specification

BinSight is a tabletop sorting bin. A person holds an item in front of a camera. A small network on the camera board names the material, a rules table maps that material to a disposal stream, and the Uno reports the stream. Low confidence leaves the lids closed.

The camera board is a Seeed XIAO ESP32-S3 Sense. The lid board is an Elegoo Uno R3. Each board has its own USB cable. The only wires between them are XIAO D6 to Uno pin 8, and a shared ground. The link runs at 9600 baud. Commands are typed on the XIAO's USB serial port: `guess` classifies once, `auto` repeats, `stop` waits.

## What one guess does

The camera grabs 4 warmup frames and drops them, then grabs 5 frames at QVGA (320×240 JPEG). Each frame is center-cropped, resized to 96×96, and run through an int8 MobileNet. The five class scores are averaged. Those scores are summed into four streams (recycle, trash, compost, special). The winning stream is accepted only if it clears the threshold below. Otherwise the code is `?`.

| Stream | Code | Accept at or above |
| --- | --- | --- |
| Recycle | R | 0.83 |
| Trash | T | 0.79 |
| Compost | C | 0.82 |
| Special | S | 0.65 |
| Unknown | ? | below the winning stream's threshold |

Material classes, in model-output order: metal can, plastic bottle or jug, other rigid plastic, glass, paper, cardboard, plastic film, food or organic, battery or electronics, other landfill. Cardboard and paper map to recycle. Plastic film and other rigid plastic map to trash. Food maps to compost. Batteries map to special, and a special result does not open a lid.

## Measured on the camera

Copied from the XIAO serial log after boot and five `guess` commands. `ms/frame` is only the network invoke. `decision_ms` is the whole guess: warmup, capture, JPEG decode, resize, and invoke.

### Camera board

| Metric | Value |
| --- | --- |
| Program storage used (bytes) | 1200407 of 3342336 (35%) |
| Global variables (bytes) | 37608 of 327680 (11%) |
| PSRAM total (KB) | 8192 |
| PSRAM free after boot (KB) | 7132 |
| Internal heap free after boot (KB) | 306 |
| Model size, int8 (KB) | 638 |
| Tensor arena reserved (KB) | 1024 |
| Tensor arena used (KB) | 207 |
| Model input | 96×96 RGB |
| Capture size | 320×240 JPEG |
| Frames averaged per guess | 5 |
| Link baud | 9600 |
| Guess 1, battery, rejected at 0.504 | 172 ms/frame, 1415 ms total |
| Guess 2, plastic bottle, rejected at 0.662 | 172 ms/frame, 1420 ms total |
| Guess 3, cardboard, rejected at 0.720 | 172 ms/frame, 1417 ms total |
| Guess 4, battery, rejected at 0.475 | 172 ms/frame, 1416 ms total |
| Guess 5, battery, accepted as special at 0.915 | 172 ms/frame, 1415 ms total |

Invoke time did not move across these five guesses. A full decision takes about 1.42 seconds. The SD card was not mounted. That does not affect these numbers. `cap` is the only command that needs the card.

### Uno

| Metric | Value |
| --- | --- |
| Program storage used (bytes) | 10870 of 32256 (33%) |
| Global variables (bytes) | |
| Supply while the link is up (mV) | 4434 |

While heartbeats were arriving, `Vcc` sat at 4434 mV and the low for that session was 4417 mV. The 3498 mV printed on `# BOOT` is the first sample, taken before the measurement has settled. The Uno also parsed one guess end to end: cardboard at 0.688, code `?`, lid closed.

The global-variable line pasted for the Uno is the same 37608-of-327680 line as the XIAO. An Uno has 2048 bytes of SRAM, so that figure is the camera board. Upload the Uno sketch once more and copy the "Global variables use" sentence from that upload.

### Link

One `SORT` line is the whole decision the Uno receives. This is guess 5, the accepted special result, plus the newline that ends it.

| Metric | Value |
| --- | --- |
| Example SORT line | `SORT S battery_electronics 0.915 SPECIAL 5 172` |
| Length of that line (bytes) | 47 |
| Time on the wire at 9600 (ms) | 49 |

Time on the wire is `47 × 10 / 9600` seconds, which is 48.96 ms, reported here as 49 ms. At 9600 baud a byte is 10 bit-times (start bit, 8 data bits, stop bit). The decision itself takes about 1.42 seconds, so the link is a small slice of that.

## Model, already measured

These numbers are from the held-out test split of `runs/binsight_augmented`, not from the camera. The Uno's global RAM is the cell that still needs the IDE upload line from the Uno, not the XIAO.

| Metric | Value |
| --- | --- |
| Train / validation / test images | 2063 / 432 / 472 |
| Input | 96×96, MobileNetV2 alpha 0.35, int8 on device |
| Material macro F1 | 0.769 |
| Stream macro F1 | 0.816 |
| Recycle F1 (support 387) | 0.925 |
| Trash F1 (support 69) | 0.671 |
| Compost F1 (support 6) | 1.000 |
| Special F1 (support 10) | 0.667 |

Compost and special have very few test images, so those two F1 scores are thin. Recycle is the stream with enough examples to trust.
