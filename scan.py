import requests, collections, time
cnt = collections.Counter(); aya = collections.Counter(); off = 0; first = True
while off < 6828:
    for attempt in range(12):
        r = requests.get(f"https://datasets-server.huggingface.co/rows?dataset=RetaSy%2Fquranic_audio_dataset&config=default&split=train&offset={off}&length=100", timeout=60)
        if r.status_code == 200: break
        print("retry", off, r.status_code, flush=True); time.sleep(20)
    else:
        print("fail", off, r.status_code); break
    rows = r.json().get("rows", [])
    if first and rows: print("keys", list(rows[0]["row"].keys()), flush=True); first = False
    for x in rows:
        w = x["row"]; cnt[(str(w["Surah"]), str(w["final_label"]))] += 1; aya[(str(w["Surah"]), str(w["Aya"]), str(w["final_label"]))] += 1
    off += 100; time.sleep(2)
print("reached", off, "rows counted", sum(cnt.values()))
for key in sorted(cnt): print("SURAH", key, cnt[key])
for key in sorted(aya): print("AYA", key, aya[key])
