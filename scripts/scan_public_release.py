"""Conservative source-release scan. Reports file/line/class only, never matched values."""
import argparse
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    'credential_variable': r'OPENAI_API_KEY|DEEPSEEK_API_KEY',
    'credential_token': r'\bsk-[A-Za-z0-9_-]{16,}',
    'bearer': r'\bBearer\b',
    'password': r'\bpassword\b',
    'private_home_secret': r'/root/\.secrets(?:/|\b)',
    'windows_absolute_path': r'\b[A-Za-z]:[/\\]',
    'private_server_path': r'/root/(?:autodl|home|miniconda|\.ssh)',
    'private_ssh_host': r'connect\.west[a-z]*\.[a-z0-9.-]+',
    'ip_address': r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
}
FORBIDDEN_SUFFIXES = {'.pt','.pth','.safetensors','.bin','.npz','.pkl','.pickle','.env','.jsonl'}

def scan(root=ROOT):
    root = Path(root)
    adjudication_file = root/'manifests/secret_scan_adjudications.json'
    approved = json.loads(adjudication_file.read_text(encoding='utf-8'))['records'] if adjudication_file.exists() else []
    # git's ignore rules define generated local/private outputs. Untracked source is scanned too.
    result = subprocess.run(['git','ls-files','--cached','--others','--exclude-standard','-z'],
                            cwd=root, capture_output=True, check=True)
    names = sorted(set(x for x in result.stdout.decode().split('\0') if x))
    findings = []
    for name in names:
        path = root/name
        if not path.is_file():
            continue  # staged deletion of an old Legacy file
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or path.name.startswith('.env'):
            findings.append({'file':name,'line':0,'kind':'forbidden_file','classification':'BLOCK'})
            continue
        if path.stat().st_size > 5_000_000:
            findings.append({'file':name,'line':0,'kind':'large_artifact','classification':'BLOCK'})
        try:
            text = path.read_text(encoding='utf-8-sig')
        except UnicodeDecodeError:
            findings.append({'file':name,'line':0,'kind':'unexpected_binary','classification':'BLOCK'})
            continue
        for line_number, line in enumerate(text.splitlines(), 1):
            for kind, pattern in PATTERNS.items():
                for match in re.finditer(pattern, line, re.I):
                    if kind == 'ip_address':
                        try:
                            ip = ipaddress.ip_address(match.group())
                        except ValueError:
                            continue
                        if not ip.is_private:
                            continue
                    # No file-wide allowlist: prior mechanical/source review binds the exact line bytes.
                    line_sha = hashlib.sha256(line.encode('utf-8')).hexdigest()
                    approval = next((a for a in approved if a['file']==name and a['kind']==kind and a['line_sha256']==line_sha), None)
                    classification = approval['classification'] if approval else 'REVIEW_REQUIRED'
                    if kind in {'credential_token','windows_absolute_path','private_home_secret','private_server_path','private_ssh_host'} and not approval:
                        classification = 'BLOCK'
                    findings.append({'file':name,'line':line_number,'kind':kind,'classification':classification})
        # Research-text tables are never an allowed release artifact.
        if path.suffix.lower()=='.csv' and any(k in text.splitlines()[0].split(',') for k in ['review_text','text','author','reviewer_id']):
            findings.append({'file':name,'line':1,'kind':'raw_review_or_author_csv','classification':'BLOCK'})
    unresolved = [x for x in findings if x['classification'] in ('BLOCK','REVIEW_REQUIRED')]
    return {'status':'PASS' if not unresolved else 'REVIEW_REQUIRED','files_scanned':len(names),
            'findings':findings,'unresolved':len(unresolved),'matched_values_logged':False,
            'scope':'Current release working tree only. Legacy history retained separately and not rewritten.'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('build/secret_scan.json'))
    a=p.parse_args(); r=scan();a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':r['status'],'files_scanned':r['files_scanned'],'unresolved':r['unresolved']}))
    raise SystemExit(0 if r['status']=='PASS' else 1)
if __name__=='__main__':main()
