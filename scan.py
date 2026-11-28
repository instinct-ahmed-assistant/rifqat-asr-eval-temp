import requests, collections, json, time
cnt = collections.Counter(); aya = collections.Counter(); off = 0
while off < 6828:
    for attempt in range(6):
        r = requests.get(f"https://datasets-server.huggingface.co/rows?dataset=RetaSy%2Fquranic_audio_dataset&config=default&split=train&offset={off}&length=100", timeout=60)
        if r.status_code == 200: break
        time.sleep(3)
    else:
        print("fail", off, r.status_code); break
    for x in r.json()["rows"]:
        w = x["row"]; cnt[(w["Surah"], w["final_label"])] += 1; aya[(w["Surah"], w["Aya"], w["final_label"])] += 1
    off += 100
print("reached", off)
for key in sorted(cnt): print("SURAH", key, cnt[key])
for key in sorted(aya): print("AYA", key, aya[key])
