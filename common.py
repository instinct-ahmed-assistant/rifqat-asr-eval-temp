import requests
def pick(label, n_per_verse):
    got = {1: [], 2: [], 3: [], 4: []}; offset = 0
    while offset < 1506:
        d = requests.get(f"https://datasets-server.huggingface.co/rows?dataset=MuazAhmad7%2FSurah_Ikhlas-Labeled_Dataset&config=default&split=train&offset={offset}&length=100", timeout=60).json()
        for r in d["rows"]:
            row = r["row"]
            v = row["verse_number"]
            if row["label_name"] == label and v in got and len(got[v]) < n_per_verse: got[v].append(row)
        offset += 100
    return [r for v in (1, 2, 3, 4) for r in got[v]]
