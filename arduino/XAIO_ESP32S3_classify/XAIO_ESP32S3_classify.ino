#include <Arduino.h>
#include <math.h>
#include <string.h>
#include "esp_camera.h"
#include "img_converters.h"
#include "FS.h"
#include "SD.h"
#include "SPI.h"
#include <esp_heap_caps.h>
#include "driver/uart.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "binsight_model.h"
#include "binsight_labels.h"

const int FRAMES_PER_BURST = 5;
const int FRAME_INTERVAL_MS = 200;
const int WARMUP_FRAMES = 4;
const int JPEG_QUALITY = 10;
const int SD_CS_PIN = 21;  // microSD CS; also the onboard LED
const size_t kArenaBytes = 1024 * 1024;
const int LINK_TX_PIN = 43;  // D6, UART0 TX to Uno pin 8
const int BUTTON_PIN = 44;   // D7, button to GND
const uint32_t LINK_BAUD = 9600;
const uint32_t BRINGUP_MS = 8000;
const uint32_t BRINGUP_BEAT_MS = 500;
const uint32_t LOOP_BEAT_MS = 2000;
const uint32_t AUTO_GAP_MS = 3000;

// UART0 on D6. USB Serial is a separate port.
HardwareSerial Link(0);

void linkBegin() {
  Link.begin(LINK_BAUD, SERIAL_8N1, -1, LINK_TX_PIN);
  uart_set_baudrate(UART_NUM_0, LINK_BAUD);
}

void linkSend(const char *line) {
  Link.println(line);
  Serial.println(line);
}

#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  10
#define SIOD_GPIO_NUM  40
#define SIOC_GPIO_NUM  39
#define Y9_GPIO_NUM    48
#define Y8_GPIO_NUM    11
#define Y7_GPIO_NUM    12
#define Y6_GPIO_NUM    14
#define Y5_GPIO_NUM    16
#define Y4_GPIO_NUM    18
#define Y3_GPIO_NUM    17
#define Y2_GPIO_NUM    15
#define VSYNC_GPIO_NUM 38
#define HREF_GPIO_NUM  47
#define PCLK_GPIO_NUM  13

String currentItem = "";
int lastBurst = -1;
String lineBuf = "";
bool sdReady = false;
bool modelReady = false;
bool linkReady = false;
bool autoSort = false;
uint32_t lastSortMs = 0;
bool buttonIsDown = false;
uint32_t buttonStableMs = 0;
uint32_t heartbeatCount = 0;
uint32_t lastHeartbeatMs = 0;
tflite::MicroInterpreter *interpreter = nullptr;
TfLiteTensor *inputTensor = nullptr;
TfLiteTensor *outputTensor = nullptr;

bool initCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;

  config.frame_size = FRAMESIZE_QVGA;
  config.pixel_format = PIXFORMAT_JPEG;
  config.jpeg_quality = JPEG_QUALITY;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.fb_count = 2;
  config.grab_mode = CAMERA_GRAB_LATEST;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed: 0x%x\n", err);
    return false;
  }
  return true;
}

bool initModel() {
  const tflite::Model *model = tflite::GetModel(TFLM_binsight_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf(
        "FATAL: model schema %u, runtime supports %d. Re-export the model.\n",
        model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }

  // Arena does not fit in internal RAM.
  uint8_t *arena = (uint8_t *)heap_caps_aligned_alloc(
      16, kArenaBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!arena) {
    Serial.println("FATAL: could not allocate the tensor arena in PSRAM.");
    return false;
  }

  static auto resolver = TFLMgetResolver();
  static tflite::MicroInterpreter staticInterpreter(model, resolver, arena, kArenaBytes);
  if (staticInterpreter.AllocateTensors() != kTfLiteOk) {
    Serial.printf("FATAL: AllocateTensors failed. Arena is %u KB.\n",
                  (unsigned)(kArenaBytes / 1024));
    return false;
  }

  interpreter = &staticInterpreter;
  inputTensor = interpreter->input(0);
  outputTensor = interpreter->output(0);
  if (inputTensor->type != kTfLiteInt8 || outputTensor->type != kTfLiteInt8) {
    Serial.println("FATAL: model input and output must be int8.");
    return false;
  }
  size_t expectBytes = (size_t)kImageSize * kImageSize * 3;
  if (inputTensor->bytes != expectBytes || outputTensor->bytes != kClassCount) {
    Serial.printf("FATAL: tensor sizes input %u output %u.\n",
                  (unsigned)inputTensor->bytes, (unsigned)outputTensor->bytes);
    return false;
  }
  if (inputTensor->params.scale == 0.0f || outputTensor->params.scale == 0.0f) {
    Serial.println("FATAL: missing quantization scale.");
    return false;
  }

  Serial.printf("Model: %u KB int8, arena used %u KB\n",
                (unsigned)(TFLMmodelLength / 1024),
                (unsigned)(interpreter->arena_used_bytes() / 1024));
  modelReady = true;
  return true;
}

// Center-crop, bilinear resize to 96x96, then pixel/127.5 - 1 quantized to int8.
bool prepareInput(const uint8_t *rgb, int width, int height) {
  int side = width < height ? width : height;
  int originX = (width - side) / 2;
  int originY = (height - side) / 2;
  int8_t *dest = inputTensor->data.int8;
  float scale = inputTensor->params.scale;
  int zeroPoint = inputTensor->params.zero_point;

  for (int y = 0; y < kImageSize; y++) {
    float srcY = ((y + 0.5f) * side) / kImageSize - 0.5f;
    int y0 = (int)floorf(srcY);
    float yWeight = srcY - y0;
    if (y0 < 0) {
      y0 = 0;
      yWeight = 0.0f;
    }
    int y1 = y0 + 1;
    if (y1 >= side) y1 = side - 1;
    if (y0 >= side) y0 = side - 1;

    for (int x = 0; x < kImageSize; x++) {
      float srcX = ((x + 0.5f) * side) / kImageSize - 0.5f;
      int x0 = (int)floorf(srcX);
      float xWeight = srcX - x0;
      if (x0 < 0) {
        x0 = 0;
        xWeight = 0.0f;
      }
      int x1 = x0 + 1;
      if (x1 >= side) x1 = side - 1;
      if (x0 >= side) x0 = side - 1;

      for (int channel = 0; channel < 3; channel++) {
        float p00 = rgb[((originY + y0) * width + (originX + x0)) * 3 + channel];
        float p01 = rgb[((originY + y0) * width + (originX + x1)) * 3 + channel];
        float p10 = rgb[((originY + y1) * width + (originX + x0)) * 3 + channel];
        float p11 = rgb[((originY + y1) * width + (originX + x1)) * 3 + channel];
        float top = p00 + (p01 - p00) * xWeight;
        float bottom = p10 + (p11 - p10) * xWeight;
        float pixel = top + (bottom - top) * yWeight;
        int quantized = (int)lroundf((pixel / 127.5f - 1.0f) / scale + zeroPoint);
        if (quantized < -128) quantized = -128;
        if (quantized > 127) quantized = 127;
        *dest++ = (int8_t)quantized;
      }
    }
  }
  return true;
}

void sortItem() {
  if (!modelReady) {
    linkSend("ERR model");
    return;
  }

  for (int i = 0; i < WARMUP_FRAMES; i++) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb) esp_camera_fb_return(fb);
  }

  float classScores[kClassCount];
  memset(classScores, 0, sizeof(classScores));
  int used = 0;
  uint32_t inferMs = 0;
  uint32_t start = millis();
  uint32_t decisionStart = start;
  Serial.println("Sorting...");

  for (int frame = 0; frame < kVoteWindow; frame++) {
    uint32_t target = start + (uint32_t)frame * FRAME_INTERVAL_MS;
    while ((int32_t)(millis() - target) < 0) delay(1);

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      Serial.printf("  frame %d: capture failed\n", frame);
      continue;
    }
    size_t rgbBytes = (size_t)fb->width * fb->height * 3;
    uint8_t *rgb = (uint8_t *)heap_caps_malloc(rgbBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!rgb) {
      linkSend("ERR psram");
      esp_camera_fb_return(fb);
      return;
    }
    bool decoded = fmt2rgb888(fb->buf, fb->len, fb->format, rgb);
    int width = fb->width;
    int height = fb->height;
    esp_camera_fb_return(fb);
    if (!decoded) {
      Serial.printf("  frame %d: JPEG decode failed\n", frame);
      heap_caps_free(rgb);
      continue;
    }
    prepareInput(rgb, width, height);
    heap_caps_free(rgb);

    uint32_t began = millis();
    if (interpreter->Invoke() != kTfLiteOk) {
      Serial.printf("  frame %d: invoke failed\n", frame);
      continue;
    }
    inferMs += millis() - began;

    float scale = outputTensor->params.scale;
    int zeroPoint = outputTensor->params.zero_point;
    for (int klass = 0; klass < kClassCount; klass++) {
      classScores[klass] += (outputTensor->data.int8[klass] - zeroPoint) * scale;
    }
    used++;
  }

  if (used == 0) {
    linkSend("ERR frames");
    return;
  }
  for (int klass = 0; klass < kClassCount; klass++) classScores[klass] /= used;

  int material = 0;
  for (int klass = 1; klass < kClassCount; klass++) {
    if (classScores[klass] > classScores[material]) material = klass;
  }

  float streamScores[kStreamCount];
  memset(streamScores, 0, sizeof(streamScores));
  for (int klass = 0; klass < kClassCount; klass++) {
    streamScores[kClassToStream[klass]] += classScores[klass];
  }
  int stream = 0;
  for (int index = 1; index < kStreamCount; index++) {
    if (streamScores[index] > streamScores[stream]) stream = index;
  }

  float confidence = streamScores[stream];
  bool accept = confidence + 0.000001f >= kStreamThresholds[stream];
  char code = accept ? kStreamCodes[stream] : kUnknownCode;
  const char *streamName = accept ? kStreamNames[stream] : "Unknown";
  const char *display = accept ? kStreamDisplays[stream] : kUnknownDisplay;
  unsigned long msPerFrame = (unsigned long)(inferMs / used);

  Serial.println("--- sort ---");
  Serial.printf("material: %s\n", kClassNames[material]);
  Serial.printf("stream: %s\n", streamName);
  if (accept) {
    Serial.printf("confidence: %.3f\n", confidence);
  } else {
    Serial.printf("confidence: %.3f  below %s %.2f\n",
                  confidence, kStreamNames[stream], kStreamThresholds[stream]);
  }
  Serial.printf("code: %c\n", code);
  Serial.printf("display: %s\n", display);
  Serial.printf("frames: %d\n", used);
  Serial.printf("ms/frame: %lu\n", msPerFrame);
  Serial.printf("decision_ms: %lu\n", (unsigned long)(millis() - decisionStart));

  char decision[96];
  snprintf(decision, sizeof(decision), "SORT %c %s %.3f %s %d %lu",
           code, kClassNames[material], confidence, display, used, msPerFrame);
  linkSend(decision);
  lastSortMs = millis();
}

String itemDir() { return "/item" + currentItem; }

String framePath(int burst, int frame) {
  char name[48];
  snprintf(name, sizeof(name), "/item%s/item%s_b%d_%02d.jpg",
           currentItem.c_str(), currentItem.c_str(), burst, frame);
  return String(name);
}

// First missing frame 00, so a reboot does not overwrite bursts.
int nextBurstNumber() {
  int b = 0;
  while (SD.exists(framePath(b, 0))) b++;
  return b;
}

void captureBurst() {
  if (!sdReady) {
    Serial.println("ERR: SD card is not mounted");
    return;
  }
  if (currentItem == "") {
    Serial.println("ERR: set an item first, e.g. `item 0001`");
    return;
  }
  int burst = nextBurstNumber();

  // Drop frames so auto-exposure settles and the spare buffer flushes.
  for (int i = 0; i < WARMUP_FRAMES; i++) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb) esp_camera_fb_return(fb);
  }

  Serial.printf("Capturing item %s burst %d...\n", currentItem.c_str(), burst);
  uint32_t start = millis();
  size_t totalBytes = 0;
  int saved = 0;

  for (int i = 0; i < FRAMES_PER_BURST; i++) {
    // Time from burst start so a slow SD write does not stretch later frames.
    uint32_t target = start + (uint32_t)i * FRAME_INTERVAL_MS;
    while ((int32_t)(millis() - target) < 0) delay(1);

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      Serial.printf("  frame %d: capture failed\n", i);
      continue;
    }

    String path = framePath(burst, i);
    File f = SD.open(path, FILE_WRITE);
    if (!f) {
      Serial.printf("  frame %d: could not open %s\n", i, path.c_str());
      esp_camera_fb_return(fb);  // return the buffer or the driver stalls
      continue;
    }
    size_t written = f.write(fb->buf, fb->len);
    f.close();

    if (written != fb->len) {
      Serial.printf("  frame %d: short write (%u of %u bytes)\n", i,
                    (unsigned)written, (unsigned)fb->len);
    } else {
      totalBytes += fb->len;
      saved++;
    }
    esp_camera_fb_return(fb);
  }

  uint32_t elapsed = millis() - start;
  lastBurst = burst;
  Serial.printf("OK item %s burst %d: %d/%d frames, %u KB, %lu ms\n",
                currentItem.c_str(), burst, saved, FRAMES_PER_BURST,
                (unsigned)(totalBytes / 1024), (unsigned long)elapsed);
  Serial.printf("   log row: %s,%d,<form>,<orientation>,<lighting>,<background>,%d\n",
                currentItem.c_str(), burst, saved);
}

void undoBurst() {
  if (!sdReady) {
    Serial.println("ERR: SD card is not mounted");
    return;
  }
  if (currentItem == "" || lastBurst < 0) {
    Serial.println("ERR: nothing to undo for this item");
    return;
  }
  int removed = 0;
  for (int i = 0; i < FRAMES_PER_BURST; i++) {
    String path = framePath(lastBurst, i);
    if (SD.exists(path) && SD.remove(path)) removed++;
  }
  Serial.printf("Deleted burst %d of item %s (%d files)\n",
                lastBurst, currentItem.c_str(), removed);
  lastBurst = -1;
}

void setItem(String id) {
  if (!sdReady) {
    Serial.println("ERR: SD card is not mounted");
    return;
  }
  id.trim();
  bool valid = id.length() == 4;
  for (unsigned i = 0; valid && i < id.length(); i++) {
    if (!isDigit(id[i])) valid = false;
  }
  if (!valid) {
    Serial.println("ERR: item ID must be 4 digits, e.g. `item 0001`");
    return;
  }
  currentItem = id;
  lastBurst = -1;
  if (!SD.exists(itemDir()) && !SD.mkdir(itemDir())) {
    Serial.printf("ERR: could not create %s\n", itemDir().c_str());
    currentItem = "";
    return;
  }
  Serial.printf("Item %s ready, next burst: %d\n", currentItem.c_str(), nextBurstNumber());
}

void listItem() {
  if (!sdReady) {
    Serial.println("ERR: SD card is not mounted");
    return;
  }
  if (currentItem == "") {
    Serial.println("ERR: no item set");
    return;
  }
  File dir = SD.open(itemDir());
  if (!dir) {
    Serial.println("ERR: could not open item directory");
    return;
  }
  int count = 0;
  File f = dir.openNextFile();
  while (f) {
    Serial.printf("  %s  %u bytes\n", f.name(), (unsigned)f.size());
    count++;
    f = dir.openNextFile();
  }
  Serial.printf("%d files\n", count);
}

void printStatus() {
  Serial.printf("Item: %s\n", currentItem == "" ? "(none)" : currentItem.c_str());
  if (sdReady && currentItem != "") Serial.printf("Next burst: %d\n", nextBurstNumber());
  if (sdReady) {
    Serial.printf("SD free: %llu MB\n",
                  (SD.totalBytes() - SD.usedBytes()) / (1024ULL * 1024ULL));
  } else {
    Serial.println("SD: not mounted");
  }
  Serial.printf("PSRAM free: %u KB\n", (unsigned)(ESP.getFreePsram() / 1024));
  Serial.printf("Model: %s\n", modelReady ? "ready" : "not ready");
}

void printMetrics() {
  Serial.println("--- metrics ---");
  Serial.printf("psram_total_kb: %u\n", (unsigned)(ESP.getPsramSize() / 1024));
  Serial.printf("psram_free_kb: %u\n", (unsigned)(ESP.getFreePsram() / 1024));
  Serial.printf("heap_free_kb: %u\n", (unsigned)(ESP.getFreeHeap() / 1024));
  if (modelReady && interpreter) {
    Serial.printf("model_kb: %u\n", (unsigned)(TFLMmodelLength / 1024));
    Serial.printf("arena_reserved_kb: %u\n", (unsigned)(kArenaBytes / 1024));
    Serial.printf("arena_used_kb: %u\n",
                  (unsigned)(interpreter->arena_used_bytes() / 1024));
  }
  Serial.printf("input_px: %d\n", kImageSize);
  Serial.println("capture_px: 320x240");
  Serial.printf("frames: %d\n", kVoteWindow);
  Serial.printf("link_baud: %lu\n", (unsigned long)LINK_BAUD);
}

void printHelp() {
  Serial.println("Commands: guess | metrics | auto | stop | item <4 digits> | cap | sort | undo | ls | status | help");
}

void handleCommand(String line) {
  line.trim();
  if (line.length() == 0) return;

  if (line.startsWith("item ")) setItem(line.substring(5));
  else if (line == "cap") captureBurst();
  else if (line == "metrics") printMetrics();
  else if (line == "guess" || line == "sort") {
    linkSend("STAGE guess");
    sortItem();
  } else if (line == "auto") {
    autoSort = true;
    linkSend("STAGE auto");
  } else if (line == "stop") {
    autoSort = false;
    linkSend("STAGE stop");
  } else if (line == "undo") undoBurst();
  else if (line == "ls") listItem();
  else if (line == "status") printStatus();
  else if (line == "help") printHelp();
  else Serial.printf("Unknown command: %s (try `help`)\n", line.c_str());
}

void linkStage(const char *stage) {
  char line[32];
  snprintf(line, sizeof(line), "STAGE %s", stage);
  linkSend(line);
}

void sendHeartbeat() {
  char line[40];
  snprintf(line, sizeof(line), "HB %lu %lu",
           (unsigned long)millis(), (unsigned long)heartbeatCount);
  heartbeatCount++;
  linkSend(line);
  lastHeartbeatMs = millis();
}

// Heartbeat before init so a brownout shows up as a restart.
void bringupHeartbeats() {
  uint32_t start = millis();
  sendHeartbeat();
  while ((uint32_t)(millis() - start) < BRINGUP_MS) {
    if ((uint32_t)(millis() - lastHeartbeatMs) >= BRINGUP_BEAT_MS) {
      sendHeartbeat();
    }
    delay(5);
  }
}

void setup() {
  linkBegin();
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  Serial.begin(LINK_BAUD);
  bringupHeartbeats();

  Serial.println("\n=== BinSight classify ===");

  if (!psramFound()) {
    Serial.println("FATAL: no PSRAM. Set Tools -> PSRAM -> OPI PSRAM and re-upload.");
    linkSend("ERR psram");
    return;
  }
  linkStage("psram");
  Serial.printf("PSRAM: %u KB\n", (unsigned)(ESP.getPsramSize() / 1024));

  if (!initModel()) {
    Serial.println("FATAL: model init failed.");
    linkSend("ERR model");
    return;
  }
  linkStage("model");

  if (!initCamera()) {
    Serial.println("FATAL: camera init failed. Check the camera board is seated.");
    linkSend("ERR camera");
    return;
  }
  uart_set_baudrate(UART_NUM_0, LINK_BAUD);
  linkStage("camera");
  Serial.println("Camera: OK (QVGA JPEG)");

  if (!SD.begin(SD_CS_PIN)) {
    Serial.println("SD mount failed. `sort` still works; `cap` needs the card.");
    linkStage("sd-none");
  } else {
    sdReady = true;
    linkStage("sd");
    Serial.printf("SD: OK, %llu MB free\n",
                  (SD.totalBytes() - SD.usedBytes()) / (1024ULL * 1024ULL));
  }

  printHelp();
  printMetrics();
  uart_set_baudrate(UART_NUM_0, LINK_BAUD);
  uint32_t linkBaud = 0;
  uart_get_baudrate(UART_NUM_0, &linkBaud);
  Serial.printf("Uno link on D6 is uart %lu. Waiting for `guess` (`auto` repeats).\n",
                (unsigned long)linkBaud);
  linkSend("READY");
  while (Serial.available()) Serial.read();
  linkReady = true;
  lastSortMs = millis();
  lastHeartbeatMs = millis();
}

void pollCaptureButton() {
  // One guess per press.
  bool down = digitalRead(BUTTON_PIN) == LOW;
  uint32_t now = millis();
  if (down == buttonIsDown) return;
  if ((uint32_t)(now - buttonStableMs) < 40) return;
  buttonStableMs = now;
  buttonIsDown = down;
  if (!down || !linkReady || !modelReady) return;
  linkSend("STAGE guess");
  sortItem();
  buttonIsDown = digitalRead(BUTTON_PIN) == LOW;
  buttonStableMs = millis();
}

void loop() {
  pollCaptureButton();

  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineBuf.length() > 0) {
        handleCommand(lineBuf);
        lineBuf = "";
      }
    } else if (lineBuf.length() < 64) {
      lineBuf += c;
    }
  }

  if ((uint32_t)(millis() - lastHeartbeatMs) >= LOOP_BEAT_MS) {
    sendHeartbeat();
  }

  if (linkReady && autoSort && modelReady && lineBuf.length() == 0 &&
      (uint32_t)(millis() - lastSortMs) >= AUTO_GAP_MS) {
    sortItem();
  }
}
