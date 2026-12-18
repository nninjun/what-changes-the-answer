"""Resume matching Ollama model blobs in parallel, then verify by SHA-256."""
import hashlib, json, subprocess, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/"models"
def fetch(job):
    url, start, end, dest = job
    for retry in range(8):
        pos=start+(dest.stat().st_size if dest.exists() else 0)
        if pos==end: break
        assert pos < end
        with dest.open("ab") as fd:
            subprocess.run(["curl","-fsSL","--connect-timeout","12","--max-time","65",
                            "--speed-time","12","--speed-limit","40000","--range",
                            f"{pos}-{end-1}",url],stdout=fd)
    assert dest.stat().st_size==end-start
    return dest
def download(tag):
    assert tag in ("instruct","think")
    layer=json.loads((ROOT/f"{tag}.json").read_text())['layers'][0]
    url="https://registry.ollama.ai/v2/library/olmo-3/blobs/"+layer['digest']
    dest=ROOT/f"{tag}.gguf"
    size=layer['size']
    start=dest.stat().st_size if dest.exists() else 0
    step=96*1024**2
    jobs=[(url,off,min(size,off+step),ROOT/f"{tag}.{off}.part") for off in range(start,size,step)]
    with ThreadPoolExecutor(4) as pool, dest.open("ab") as out:
        for part in pool.map(fetch,jobs):
            with part.open("rb") as f: shutil.copyfileobj(f,out)
            out.flush()
            print(tag,out.tell(),"/",size,flush=True)
    with dest.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
    assert "sha256:"+sha==layer['digest']
    print(tag,sha,"verified",flush=True)
    for job in jobs: job[-1].unlink()
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool: list(pool.map(download,sys.argv[1:]))
