"""Receive already-completed artifacts through one quota-bounded chunk at a time.

Run on the Mac after recover_archive.sbatch starts. Each verified chunk is saved
locally before acknowledging it; the producer deletes its own chunk. No training.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import time

HOST='c115550802@hpclogin02.cs.nycu.edu.tw'
REMOTE='tai_independent_confirmation_20261202'
OPTIONS=['-o','ControlPath=/tmp/tai-hpc-control','-o','BatchMode=yes']


def remote(command):
    return subprocess.run(['ssh',*OPTIONS,HOST,command],capture_output=True,text=True)


def main():
    base=Path(__file__).resolve().parent
    download=base/'downloads';download.mkdir(exist_ok=True)
    partial=download/'artifacts_856249.tar.gz.partial'
    final=download/'artifacts_856249.tar.gz'
    if final.exists():raise FileExistsError('Complete archive already exists')
    offset=partial.stat().st_size if partial.exists() else 0
    if offset%(8*1024*1024):raise ValueError('Local prefix is not a complete chunk boundary')
    deadline=time.monotonic()+280
    expected=offset//(8*1024*1024);manifest=None
    with partial.open('ab') as output:
        while True:
            if time.monotonic()>deadline:raise TimeoutError('Transfer deadline; local prefix preserved')
            if manifest is None:
                r=remote(f'cat "$HOME/{REMOTE}/archive_856249.json"')
                if r.returncode:time.sleep(.5);continue
                manifest=json.loads(r.stdout)
            if output.tell()==manifest['archive_bytes']:break
            r=remote(f'cat "$HOME/{REMOTE}/transfer2_856249.ready.json"')
            if r.returncode:time.sleep(.2);continue
            try:state=json.loads(r.stdout)
            except ValueError:time.sleep(.2);continue
            if not state or state['index']<expected:time.sleep(.2);continue
            if state['index']!=expected:raise ValueError('Unexpected transfer chunk sequence')
            if state['file']!=f'transfer2_856249_{expected}.part':raise ValueError('Unexpected chunk path')
            local=download/'transfer.part'
            subprocess.run(['scp',*OPTIONS,f'{HOST}:{REMOTE}/{state["file"]}',str(local)],check=True)
            chunk=local.read_bytes()
            if len(chunk)!=state['bytes'] or hashlib.sha256(chunk).hexdigest()!=state['sha256']:
                raise ValueError('Chunk hash mismatch; remote source preserved')
            output.write(chunk);output.flush()
            import os
            os.fsync(output.fileno())
            ack=remote(f'printf "%s\\n" {expected} > "$HOME/{REMOTE}/transfer2_856249.ack"')
            if ack.returncode:raise RuntimeError('Acknowledgement failed; local prefix preserved')
            local.unlink();expected+=1
            if expected%10==0:print(f'Recovered {output.tell()}/{manifest["archive_bytes"]} bytes',flush=True)
    h=hashlib.sha256()
    with partial.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    if h.hexdigest()!=manifest['archive_sha256']:raise ValueError('Full archive hash mismatch')
    partial.rename(final)
    (base/'job_records/archive_856249.json').write_text(json.dumps(dict(**manifest,local_archive=str(final),
                   local_sha256=h.hexdigest(),verified_chunks=expected,status='verified'),indent=2)+'\n')
    print('FULL_ARCHIVE_SHA256_VERIFIED',str(final),h.hexdigest(),flush=True)


if __name__=='__main__':main()
