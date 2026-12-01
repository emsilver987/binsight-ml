#include <EEPROM.h>
#include <LiquidCrystal.h>
#include <SoftwareSerial.h>

SoftwareSerial linkPort(8, 9);  // RX pin 8 from XIAO D6, TX pin 9 unused
LiquidCrystal lcd(7, 6, 5, 4, 3, 2);  // RS, E, D4, D5, D6, D7

const uint32_t STAT_MS = 5000;
const uint8_t LINE_Q = 4;
const uint8_t EE_MAGIC = 0xB1;

// Optiboot clears MCUSR before setup; save it from .init3.
uint8_t resetFlags __attribute__((section(".noinit"), used));

void captureResetFlags() __attribute__((naked, used, section(".init3")));
void captureResetFlags() {
  __asm__ __volatile__(
      "in __tmp_reg__, %[mcusr]\n\t"
      "sts resetFlags, __tmp_reg__\n\t"
      "out %[mcusr], __zero_reg__\n\t"
      :: [mcusr] "I"(_SFR_IO_ADDR(MCUSR)));
}

char lineBuf[80];
uint8_t lineLen = 0;
bool lineTrunc = false;
uint8_t lineExtra = 0;

char lineQ[LINE_Q][80];
bool lineQTrunc[LINE_Q];
uint8_t lineQExtra[LINE_Q];
uint8_t lineQHead = 0;
uint8_t lineQTail = 0;
uint8_t lineQCount = 0;

char cmdBuf[16];
uint8_t cmdLen = 0;

char lastLine[24];

bool cameraReady = false;
bool lcdIdle = true;
char lastStage[16];
uint16_t resetCount = 0;
uint32_t byteCount = 0;
uint32_t weirdBytes = 0;
uint32_t lineCount = 0;
uint32_t missedLines = 0;
uint32_t lastByteMs = 0;
uint32_t lastStatMs = 0;
uint32_t ledOffAt = 0;
int lastVcc = 0;
int minVcc = 6000;

uint8_t vccSamples = 0;

int vccFromRaw(uint16_t raw) {
  // A glitch reading wraps a 16-bit int into nonsense like min=-232.
  if (raw < 180 || raw > 400) return -1;
  long mv = 1100L * 1024L / raw;
  if (mv < 3000 || mv > 6000) return -1;
  return (int)mv;
}

void startVcc() {
  // Measure the bandgap against AVCC to estimate the Uno's 5 V rail.
  ADMUX = _BV(REFS0) | _BV(MUX3) | _BV(MUX2) | _BV(MUX1);
  ADCSRA |= _BV(ADSC);
  while (ADCSRA & _BV(ADSC)) {
  }
  (void)ADC;
  ADCSRA |= _BV(ADSC);
  while (ADCSRA & _BV(ADSC)) {
  }
  int mv = vccFromRaw(ADC);
  if (mv > 0) lastVcc = mv;
  ADCSRA |= _BV(ADSC);
}

void sampleVcc() {
  if (ADCSRA & _BV(ADSC)) return;
  uint16_t raw = ADC;
  ADCSRA |= _BV(ADSC);
  int mv = vccFromRaw(raw);
  if (mv < 0) return;
  lastVcc = mv;
  vccSamples++;
  if (vccSamples < 8) return;
  if (mv < minVcc) minVcc = mv;
}

void loadResetCount() {
  if (EEPROM.read(0) != EE_MAGIC) {
    resetCount = 1;
  } else {
    resetCount = EEPROM.read(1) | ((uint16_t)EEPROM.read(2) << 8);
    if (resetCount == 0xFFFF) resetCount = 0;
    resetCount++;
  }
  EEPROM.update(0, EE_MAGIC);
  EEPROM.update(1, (uint8_t)(resetCount & 0xFF));
  EEPROM.update(2, (uint8_t)(resetCount >> 8));
}

bool isText(uint8_t c) {
  return c == '\t' || (c >= 32 && c < 127);
}

void pulseLed() {
  digitalWrite(LED_BUILTIN, HIGH);
  ledOffAt = millis() + 40;
}

void serviceLed() {
  if (ledOffAt != 0 && (int32_t)(millis() - ledOffAt) >= 0) {
    digitalWrite(LED_BUILTIN, LOW);
    ledOffAt = 0;
  }
}

int lidForCode(char code) {
  if (code == 'R') return 0;
  if (code == 'T') return 1;
  if (code == 'C') return 2;
  return -1;
}

const char *streamForCode(char code) {
  if (code == 'R') return "Recycle";
  if (code == 'T') return "Trash";
  if (code == 'C') return "Compost";
  if (code == 'S') return "Special";
  return "Unknown";
}

void printEscaped(const char *s, uint8_t n) {
  for (uint8_t i = 0; i < n; i++) {
    uint8_t c = (uint8_t)s[i];
    if (c >= 32 && c < 127 && c != '\\') {
      Serial.print((char)c);
    } else {
      Serial.print("\\x");
      if (c < 16) Serial.print('0');
      Serial.print(c, HEX);
    }
  }
}

void showWait() {
  lcdIdle = false;
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("BinSightML");
  lcd.setCursor(0, 1);
  lcd.print("WAIT");
}

void showResult(char code, float confidence) {
  lcdIdle = false;
  const char *word = "UNKNOWN";
  if (code == 'R') word = "RECYCLE";
  else if (code == 'T') word = "TRASH";
  else if (code == 'C') word = "COMPOST";
  else if (code == 'S') word = "SPECIAL";
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print(code);
  lcd.print(' ');
  lcd.print(word);
  lcd.setCursor(0, 1);
  lcd.print("conf ");
  lcd.print(confidence, 3);
}

void printSort(char code, const char *material, float confidence,
               const char *display, int frames, unsigned long msPerFrame) {
  int lid = lidForCode(code);
  Serial.println("# SORT ok");
  Serial.println("--- sort ---");
  Serial.print("material: ");
  Serial.println(material);
  Serial.print("stream: ");
  Serial.println(streamForCode(code));
  Serial.print("confidence: ");
  Serial.println(confidence, 3);
  Serial.print("code: ");
  Serial.println(code);
  Serial.print("display: ");
  Serial.println(display);
  Serial.print("frames: ");
  Serial.println(frames);
  Serial.print("ms/frame: ");
  Serial.println(msPerFrame);
  showResult(code, confidence);
  if (lid < 0) {
    Serial.println("lid: closed");
  } else {
    Serial.print("lid: ");
    Serial.print(lid);
    Serial.println(" open");
  }
  Serial.println();
}

void printStat() {
  Serial.print("# t=");
  Serial.print(millis() / 1000);
  Serial.print("s lines=");
  Serial.print(lineCount);
  Serial.print(" rx=");
  Serial.print(byteCount);
  Serial.print(" weird=");
  Serial.print(weirdBytes);
  Serial.print(" tail=\"");
  printEscaped(lastLine, (uint8_t)strlen(lastLine));
  Serial.print("\" ");
  Serial.println(cameraReady ? "link" : "no-link");
}

void rememberLine(const char *line, uint8_t n) {
  uint8_t keep = n;
  if (keep > sizeof(lastLine) - 1) keep = sizeof(lastLine) - 1;
  memcpy(lastLine, line, keep);
  lastLine[keep] = '\0';
}

void handleLine(char *line, bool truncated, uint8_t extra) {
  lineCount++;
  uint8_t n = (uint8_t)strlen(line);
  uint8_t weird = 0;
  for (uint8_t i = 0; i < n; i++) {
    if (!isText((uint8_t)line[i])) weird++;
  }
  rememberLine(line, n);
  pulseLed();

  Serial.print("# LINE t=");
  Serial.print(millis());
  Serial.print(" len=");
  Serial.print(n);
  if (truncated) {
    Serial.print(" trunc=");
    Serial.print(extra);
  }
  Serial.print(" weird=");
  Serial.print(weird);
  Serial.print(" \"");
  // Cap the echo so a binary line cannot stall the UART and drop what follows.
  uint8_t show = n;
  if (show > 32) show = 32;
  printEscaped(line, show);
  if (show < n) Serial.print("...");
  Serial.println("\"");

  if (weird > 0) return;

  if (strcmp(line, "stat") == 0) {
    printStat();
    return;
  }
  if (strncmp(line, "HB ", 3) == 0) {
    cameraReady = true;
    if (lcdIdle) {
      lcd.setCursor(0, 1);
      lcd.print("linked, press  ");
    }
    Serial.print("# LINK heartbeat ");
    Serial.println(line);
    return;
  }
  if (strcmp(line, "ALIVE") == 0) {
    cameraReady = true;
    Serial.println("# LINK alive");
    return;
  }
  if (strncmp(line, "STAGE ", 6) == 0) {
    uint8_t copied = 0;
    const char *name = line + 6;
    while (name[copied] != '\0' && copied < sizeof(lastStage) - 1) {
      lastStage[copied] = name[copied];
      copied++;
    }
    lastStage[copied] = '\0';
    Serial.print("# LINK ");
    Serial.println(line);
    if (strcmp(name, "guess") == 0) showWait();
    return;
  }
  if (strcmp(line, "READY") == 0) {
    cameraReady = true;
    Serial.println("# LINK ready");
    Serial.println("Camera connected.");
    Serial.println();
    return;
  }
  if (strncmp(line, "ERR", 3) == 0) {
    Serial.print("# LINK error ");
    Serial.println(line);
    return;
  }

  // avr-libc sscanf has no %f unless the float scanf library is linked.
  char code;
  char material[32];
  float confidence = 0;
  char display[16];
  int frames = 0;
  unsigned long msPerFrame = 0;
  if (!parseSort(line, &code, material, &confidence, display, &frames, &msPerFrame)) return;
  cameraReady = true;
  printSort(code, material, confidence, display, frames, msPerFrame);
}

bool parseSort(const char *line, char *code, char *material, float *confidence,
               char *display, int *frames, unsigned long *msPerFrame) {
  if (strncmp(line, "SORT ", 5) != 0) return false;
  const char *p = line + 5;
  if (p[0] == '\0' || p[1] != ' ') return false;
  *code = p[0];
  p += 2;

  uint8_t n = 0;
  while (*p != '\0' && *p != ' ' && n < 31) material[n++] = *p++;
  material[n] = '\0';
  if (n == 0 || *p != ' ') return false;
  p++;

  *confidence = atof(p);
  while (*p != '\0' && *p != ' ') p++;
  if (*p != ' ') return false;
  p++;

  n = 0;
  while (*p != '\0' && *p != ' ' && n < 15) display[n++] = *p++;
  display[n] = '\0';
  if (n == 0 || *p != ' ') return false;
  p++;

  *frames = atoi(p);
  while (*p != '\0' && *p != ' ') p++;
  if (*p != ' ') return false;
  p++;
  *msPerFrame = strtoul(p, NULL, 10);
  return true;
}

void feedLine(char c) {
  if (c == '\n' || c == '\r') {
    if (lineLen == 0) return;
    lineBuf[lineLen] = '\0';
    if (lineQCount < LINE_Q) {
      memcpy(lineQ[lineQHead], lineBuf, lineLen + 1);
      lineQTrunc[lineQHead] = lineTrunc;
      lineQExtra[lineQHead] = lineExtra;
      lineQHead = (uint8_t)((lineQHead + 1) % LINE_Q);
      lineQCount++;
    } else {
      missedLines++;
    }
    lineLen = 0;
    lineTrunc = false;
    lineExtra = 0;
    return;
  }
  if (lineLen < sizeof(lineBuf) - 1) {
    lineBuf[lineLen++] = c;
  } else {
    lineTrunc = true;
    if (lineExtra < 255) lineExtra++;
  }
}

void readMonitor() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (cmdLen == 0) continue;
      cmdBuf[cmdLen] = '\0';
      if (strcmp(cmdBuf, "ping") == 0) {
        Serial.println("# PONG");
      } else if (strcmp(cmdBuf, "guess") == 0 || strcmp(cmdBuf, "auto") == 0 ||
                 strcmp(cmdBuf, "stop") == 0) {
        Serial.print("# CMD ");
        Serial.println(cmdBuf);
        linkPort.println(cmdBuf);
      } else {
        Serial.print("# unknown ");
        Serial.println(cmdBuf);
      }
      cmdLen = 0;
    } else if (cmdLen < sizeof(cmdBuf) - 1) {
      cmdBuf[cmdLen++] = c;
    }
  }
}

void drain() {
  while (linkPort.available()) {
    char c = linkPort.read();
    byteCount++;
    lastByteMs = millis();
    if (c != '\n' && c != '\r' && !isText((uint8_t)c)) weirdBytes++;
    feedLine(c);
    pulseLed();
    sampleVcc();
  }
}

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  loadResetCount();
  startVcc();
  Serial.begin(9600);
  linkPort.begin(9600);
  lcd.begin(16, 2);
  lcd.print("BinSightML");
  lcd.setCursor(0, 1);
  lcd.print("press button");

  Serial.print("# BOOT rst=");
  Serial.print(resetCount);
  Serial.print(" Vcc=");
  Serial.println(lastVcc);
  Serial.println("# pin 8 is the camera. ping, guess, auto, stop");
  lastStatMs = millis();
  memset(lastLine, 0, sizeof(lastLine));
  lastStage[0] = '\0';
}

void loop() {
  readMonitor();
  drain();
  sampleVcc();
  serviceLed();

  if (lineQCount > 0) {
    uint8_t slot = lineQTail;
    lineQTail = (uint8_t)((lineQTail + 1) % LINE_Q);
    lineQCount--;
    handleLine(lineQ[slot], lineQTrunc[slot], lineQExtra[slot]);
  }

  if ((uint32_t)(millis() - lastStatMs) >= STAT_MS) {
    lastStatMs = millis();
    printStat();
  }
}
