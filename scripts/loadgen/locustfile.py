"""Load profiles for Online Boutique.  Usage:
   pip install -r requirements-loadgen.txt
   LOAD_PROFILE=spike locust -f scripts/loadgen/locustfile.py --headless -H http://localhost:8080 -t 60m
Profiles: steady | diurnal | spike | flashcrowd
"""
import math
import os

from locust import HttpUser, LoadTestShape, between, task

PROFILE = os.environ.get("LOAD_PROFILE", "diurnal")


class Shopper(HttpUser):
    wait_time = between(1, 3)

    @task(5)
    def home(self):
        self.client.get("/")

    @task(3)
    def product(self):
        self.client.get("/product/OLJCESPC7Z")

    @task(1)
    def cart(self):
        self.client.get("/cart")


class Shape(LoadTestShape):
    base, amp = 40, 30           # users

    def tick(self):
        t = self.get_run_time()
        if PROFILE == "steady":
            users = self.base
        elif PROFILE == "diurnal":          # 1 "day" = 30 minutes of wall-clock time
            users = self.base + self.amp * math.sin(2 * math.pi * t / 1800)
        elif PROFILE == "spike":            # random-looking short spikes every ~7 min
            users = self.base + (self.amp * 3 if (t % 420) < 60 else 0)
        elif PROFILE == "flashcrowd":
            users = self.base + (self.amp * 4 if 900 < t < 1500 else 0)
        else:
            raise ValueError(PROFILE)
        return (max(int(users), 1), 10)
