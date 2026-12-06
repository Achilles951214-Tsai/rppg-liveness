"""
從 Wikimedia Commons 下載公開授權的測試影片到 web_videos/。
  real_*  : Wikitongues 計畫的真人對鏡頭說話影片 (CC BY / CC BY-SA)
  fake_*  : deepfake / AI 生成的人臉影片
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

VIDEOS = {
    "real_marta.webm": "File:WIKITONGUES- Marta speaking Polish.webm",
    "real_mirela.webm": "File:WIKITONGUES- Mirela speaking Bosnian.webm",
    "real_niluh.webm": "File:WIKITONGUES - Ni Luh speaking Balinese.webm",
    "real_orsolya.webm": "File:WIKITONGUES- Orsolya speaking Hungarian.webm",
    "real_samuel.webm": "File:Samuel speaking Gaa (Wikitongues and AfroCrowd).webm",
    "fake_deepfake_kim.webm": "File:Dictators - Kim Jong-Un by RepresentUs.webm",
    "fake_deepfake_putin.webm": "File:Vladimir Putin warning Americans on election interference and increasing political divide.webm",
    "fake_ai_lepper.webm": "File:Lepper AI video 2025.webm",
}
UA = {"User-Agent": "rppg-test-script/0.1"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_videos")


def file_url(title):
    q = urllib.parse.urlencode({"action": "query", "format": "json", "titles": title,
                                "prop": "imageinfo", "iiprop": "url"})
    req = urllib.request.Request("https://commons.wikimedia.org/w/api.php?" + q, headers=UA)
    pages = json.load(urllib.request.urlopen(req, timeout=30))["query"]["pages"]
    return next(iter(pages.values()))["imageinfo"][0]["url"]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, title in VIDEOS.items():
        dst = os.path.join(OUT, name)
        if os.path.exists(dst):
            print("已存在", name)
            continue
        for attempt in range(4):
            try:
                req = urllib.request.Request(file_url(title), headers=UA)
                with urllib.request.urlopen(req, timeout=120) as r, open(dst + ".part", "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                os.replace(dst + ".part", dst)
                print(f"已下載 {name}  ({os.path.getsize(dst) / 1e6:.1f} MB)", flush=True)
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt == 3:
                    print(f"下載失敗 {name}: {e}", flush=True)
                    break
                time.sleep(30 * (attempt + 1))     # 被限流: 等久一點再試
        time.sleep(5)                              # 每支之間間隔, 避免被限流
