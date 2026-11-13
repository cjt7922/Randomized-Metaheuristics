class Metrics:
    def __init__(self, snapshot_interval: int):
        self.snapshot_interval = snapshot_interval

    def snapshot(self):
        print("Snapshot")