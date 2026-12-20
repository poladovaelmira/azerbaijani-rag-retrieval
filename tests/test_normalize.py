import sys
sys.path.insert(0, "src")
from normalize import az_lower, tokenize

assert az_lower("Işıq") == "ışıq"
assert az_lower("İstanbul") == "istanbul"
assert az_lower("ŞƏKİ") == "şəki"
assert az_lower("ƏLİ") == "əli"
assert tokenize("Məktəblərdə, məktəbdən!") == ["məktəblərdə", "məktəbdən"]
assert len("İ".lower()) == 2          # Python's default lower-casing bug
assert len(az_lower("İ")) == 1        # our fixed version
print("All normalisation tests passed")