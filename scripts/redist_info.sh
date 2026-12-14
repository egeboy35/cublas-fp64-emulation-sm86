cd /root/lab/dl
for v in 13.5.1 13.5.0 13.3.0; do
  [ -f redistrib_$v.json ] || curl -fsSL -o redistrib_$v.json https://developer.download.nvidia.com/compute/cuda/redist/redistrib_$v.json || rm -f redistrib_$v.json
done
ls redistrib_*.json
python3 - <<'EOF'
import json, glob
for f in sorted(glob.glob('/root/lab/dl/redistrib_*.json')):
    j = json.load(open(f))
    print('==', f.split('/')[-1], j.get('release_label'))
    for c in ['libcusolver', 'libcufft', 'libcurand', 'cuda_nvrtc', 'libnvjitlink', 'libcusparse', 'libcublas']:
        if c in j and 'linux-x86_64' in j[c]:
            p = j[c]['linux-x86_64']
            print(f"  {c:14s} {j[c]['version']:14s} {int(p['size'])/1e6:8.1f} MB  {p['relative_path']}  {p['sha256']}")
EOF
