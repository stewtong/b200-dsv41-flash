"""Verify each study against its own reviewed inventory."""
import profile_controls1214
import replay_window1214
from replay1214 import require

PINS = {
    "1214-profile-controls": "e99e777bb8d390f65b5e63d9f3e0b49a9a8e102ffb883db249bc5f5849bb6607",
    "1214-prefix-replay": "b66b8c29879b92f1001f23820d63a0a54ad8525e4fac0dad15f2249d7b988b85",
}


def verify(root):
    require(root.name in PINS, "unregistered study")
    if root.name == "1214-prefix-replay":
        return replay_window1214.verify(root, PINS[root.name])
    return profile_controls1214.verify(root, PINS[root.name])
