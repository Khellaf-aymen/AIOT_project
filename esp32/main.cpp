#include <ESP32Servo.h>
#include <DHTesp.h>

// ESP32 GPIO assignments
#define TRIG_PIN 5
#define ECHO_PIN 18
#define SERVO_PIN 19
#define PIR_PIN 27
#define DHT_PIN 4
#define RED_LED 13
#define GREEN_LED 14

// Hardware objects
Servo lidServo;
DHTesp dht;

// Configuration
const int CLOSED_ANGLE = 0;
const int OPEN_ANGLE = 90;

const float EMPTY_DISTANCE = 30.0;  // cm, distance when bin is empty
const float FULL_DISTANCE = 5.0;    // cm, distance when bin is full
const int FULL_THRESHOLD = 80;      // % fill level considered "full"

const unsigned long LID_OPEN_TIME = 3000;   // ms
const unsigned long SENSOR_INTERVAL = 2000; // ms

// State
bool lidOpen = false;
unsigned long lidOpenAt = 0;
unsigned long lastSensorRead = 0;

float distanceCm = -1;
float temperature = NAN;
float humidity = NAN;
int fillLevel = 0;

// Read ultrasonic distance (cm), -1 on timeout
float readDistance() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);

  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  long duration = pulseIn(ECHO_PIN, HIGH, 30000);

  if (duration == 0) {
    return -1;
  }

  return duration * 0.0343 / 2.0;
}

// Calculate bin fill percentage
int calculateFillLevel(float distance) {
  if (distance < 0) return fillLevel;

  float percentage =
    (EMPTY_DISTANCE - distance) /
    (EMPTY_DISTANCE - FULL_DISTANCE) * 100.0;

  return constrain((int)percentage, 0, 100);
}

void setup() {
  Serial.begin(115200);

  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  pinMode(PIR_PIN, INPUT);

  pinMode(RED_LED, OUTPUT);
  pinMode(GREEN_LED, OUTPUT);

  ESP32PWM::allocateTimer(0);
  lidServo.setPeriodHertz(50);
  lidServo.attach(SERVO_PIN, 500, 2400);
  lidServo.write(CLOSED_ANGLE);

  dht.setup(DHT_PIN, DHTesp::DHT22);

  // Make the first sensor reading happen immediately
  lastSensorRead = millis() - SENSOR_INTERVAL;

  Serial.println("Smart Waste Bin Started");
}

void loop() {
  unsigned long now = millis();

  // Read motion sensor
  bool motionDetected = digitalRead(PIR_PIN);

  // Open lid when motion is detected and bin is not full
  if (motionDetected && !lidOpen && fillLevel < FULL_THRESHOLD) {
    lidServo.write(OPEN_ANGLE);
    lidOpen = true;
    lidOpenAt = now;

    Serial.println("Motion detected: Lid opened");
  }

  // Close lid after the configured duration
  if (lidOpen && now - lidOpenAt >= LID_OPEN_TIME) {
    lidServo.write(CLOSED_ANGLE);
    lidOpen = false;

    Serial.println("Lid closed");
  }

  // Read sensors periodically
  if (now - lastSensorRead >= SENSOR_INTERVAL) {
    lastSensorRead = now;

    // Only measure fill level while the lid is closed
    if (!lidOpen) {
      distanceCm = readDistance();
      if (distanceCm > 0) {
        fillLevel = calculateFillLevel(distanceCm);
      }
    }

    TempAndHumidity data = dht.getTempAndHumidity();
    bool dhtOk = (dht.getStatus() == DHTesp::ERROR_NONE);
    if (dhtOk) {
      temperature = data.temperature;
      humidity = data.humidity;
    }

    bool binFull = fillLevel >= FULL_THRESHOLD;

    digitalWrite(RED_LED, binFull ? HIGH : LOW);
    digitalWrite(GREEN_LED, binFull ? LOW : HIGH);

    // Display sensor readings
    Serial.println("\n--- Smart Waste Bin ---");

    Serial.print("Distance: ");
    Serial.print(distanceCm);
    Serial.println(" cm");

    Serial.print("Fill level: ");
    Serial.print(fillLevel);
    Serial.println("%");

    if (dhtOk) {
      Serial.print("Temperature: ");
      Serial.print(temperature);
      Serial.println(" C");

      Serial.print("Humidity: ");
      Serial.print(humidity);
      Serial.println("%");
    } else {
      Serial.println("DHT read failed");
    }

    Serial.print("Motion: ");
    Serial.println(motionDetected ? "Detected" : "None");

    Serial.print("Lid: ");
    Serial.println(lidOpen ? "Open" : "Closed");

    Serial.print("Status: ");
    Serial.println(binFull ? "FULL" : "Available");
  }
}