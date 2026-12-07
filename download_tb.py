import os, re, urllib.request
base = "https://tablebase.lichess.ovh/tables/standard/3-4-5/"
dest = os.path.expanduser("~/Documents/chess-project/syzygy")
os.makedirs(dest, exist_ok=True)
html = urllib.request.urlopen(base).read().decode()
files = sorted(set(re.findall(r'href="([^"]+\.rtb[wz])"', html)))
print(len(files), "files found")
for f in files:
    path = os.path.join(dest, f)
    if os.path.exists(path):
        continue
    urllib.request.urlretrieve(base + f, path)
    print("got", f)
print("done")
