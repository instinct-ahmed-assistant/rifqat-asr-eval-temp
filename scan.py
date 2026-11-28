import requests, collections, json, time
c = collections.Counter(); ay = collections.defaultdict(collections.Counter); off = 0
while off < 6828:
    for k in range(6):
        r = requests.get(f"https://datasets-server.huggingface.co/rows?dataset=RetaSy%2Fquranic_audio_dataset&config=default&split=train&offset={off}&length=100", timeout=60)
        if r.status_code == 200: break
        time.sleep(3)
    else:
        print("fail", off, r.status_code); break
    for x in r.json()["rows"]:
        w = x["row"]; c[(w["Surah"], w["final_label"])] += 1; ay[(w["Surah"], w["Aya"], w["final_label"])] += 1
    off += 100
print("reached", off)
for s in sorted({k[0] for k in c}): print("SURAH", s, {k[1]: v for k, v in c.items() if k[0] == s})
for k, v in sorted(ay.items()): print("AYA", k, v)
