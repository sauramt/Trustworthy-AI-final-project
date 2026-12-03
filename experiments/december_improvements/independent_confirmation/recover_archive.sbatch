#!/bin/bash
# Transfer completed outputs through bounded home-space chunks; no training/GPU.
#SBATCH -A dlp
#SBATCH -p class_nodes
#SBATCH -q dlp_qos
#SBATCH --nodelist=cmpt046
#SBATCH --gres=none
#SBATCH -c 1
#SBATCH --mem=256M
#SBATCH -t 00:05:00
#SBATCH -J tai_indep_recover
set -euo pipefail
export TAI_STUDY_HOME="$HOME/tai_independent_confirmation_20261202"
export TAI_STUDY_WORK="$(cat "$TAI_STUDY_HOME/SUBMITTED_WORKDIR")"
/tmp/tai-december-c115550802-854018/venv/bin/python - <<'PY'
import hashlib,json,os,pathlib,tarfile,time
home=pathlib.Path(os.environ['TAI_STUDY_HOME']);work=pathlib.Path(os.environ['TAI_STUDY_WORK'])
archive=work/'artifacts_856249.tar.gz'
assert (work/'study/analysis/VERIFICATION.json').is_file()
assert json.loads((home/'audit_856250.json').read_text())['status']=='passed'
# Export compact records first; never rewrite an existing export.
compact=home/'compact_856249.tar.gz'
if not compact.exists():
 with tarfile.open(compact,'x:gz') as tar:
    for p in sorted((work/'study').rglob('*')):
        if not p.is_file() or p.suffix not in {'.json','.csv','.md','.pdf','.png'}:continue
        if 'gpu_smoke' in p.parts or 'mpl' in p.parts:continue
        tar.add(p,arcname=str(p.relative_to(work)))
manifest_path=home/'archive_856249.json'
if manifest_path.exists():
    manifest=json.loads(manifest_path.read_text())
    assert manifest['archive_bytes']==archive.stat().st_size
else:
    h=hashlib.sha256()
    with archive.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    manifest=dict(job_id=856249,archive_bytes=archive.stat().st_size,archive_sha256=h.hexdigest(),
                  remote_archive=str(archive),compact_bytes=compact.stat().st_size,
                  chunk_bytes=8*1024*1024)
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
manifest['recovery_cpu_job']=os.environ['SLURM_JOB_ID']
print(json.dumps(manifest),flush=True)
prefix_path=home/'RECOVERY_PREFIX.json'
prefix=json.loads(prefix_path.read_text()) if prefix_path.exists() else dict(prefix_bytes=0)
offset=int(prefix['prefix_bytes'])
assert offset%manifest['chunk_bytes']==0 and offset<=manifest['archive_bytes']
if offset:
    h=hashlib.sha256()
    with archive.open('rb') as f:
        left=offset
        while left:
            b=f.read(min(left,1024*1024));h.update(b);left-=len(b)
    assert h.hexdigest()==prefix['prefix_sha256'], 'Local prefix differs from original archive'
ready=home/'transfer2_856249.ready.json';ack=home/'transfer2_856249.ack'
ready.write_text('{}');ack.write_text(str(offset//manifest['chunk_bytes']-1))
start=time.monotonic()
with archive.open('rb') as f:
    f.seek(offset);index=offset//manifest['chunk_bytes']
    while True:
        chunk=f.read(manifest['chunk_bytes'])
        if not chunk:break
        part=home/f'transfer2_856249_{index}.part'
        with part.open('xb') as out:out.write(chunk);out.flush();os.fsync(out.fileno())
        state=dict(index=index,bytes=len(chunk),sha256=hashlib.sha256(chunk).hexdigest(),file=part.name)
        with ready.open('w') as r:r.write(json.dumps(state));r.flush();os.fsync(r.fileno())
        # Persistent content acknowledgements avoid NFS negative-dentry caching
        # when another host deletes/recreates a single handshake pathname.
        while True:
            try:
                if int(ack.read_text())>=index:break
            except ValueError:pass # Reader can see the brief remote printf truncation.
            if time.monotonic()-start>260:raise TimeoutError('Receiver inactive; complete source archive preserved')
            time.sleep(.1)
        part.unlink();index+=1
(home/'transfer_856249.COMPLETE.json').write_text(json.dumps(dict(chunks=index,**manifest),indent=2)+'\n')
print('QUOTA_SAFE_TRANSFER_COMPLETE',index,flush=True)
PY
