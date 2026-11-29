from adafruit_servokit import ServoKit
import time
kit = ServoKit(channels=16)

print("channel 0 to 0")
kit.servo[0].angle = 0
time.sleep(1)
print("channel 1 to 0")
kit.servo[1].angle = 0
time.sleep(1)
print("channel 0 to 180")
kit.servo[0].angle = 180
time.sleep(1)
print("channel 1 to 180")
kit.servo[1].angle = 180
time.sleep(1)
print("done")
