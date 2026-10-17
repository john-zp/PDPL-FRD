from pathlib import Path
import hashlib,json,os,stat,sys,sysconfig
ROOT=Path(__file__).resolve().parents[2]
def digest(raw):return hashlib.sha256(raw).hexdigest()
def safe(relative):
 p=(ROOT/relative).resolve()
 if not p.is_relative_to(ROOT):raise ValueError("scope escape")
 return p

class InputAudit:
    """Read allowlist under research root; only this run may write outputs.

    Third-party libraries under the accepted Python environment and the exact
    approved model files are readable. Training cannot read CSVs, old results,
    other experiment data, secrets, or another method's inputs. The only phase
    transition enlarges Revised's input set after step 200.
    """
    def __init__(self, research_root, allowed, output, env_root, sidecar=None, runtime_read_permissions=()):
        self.research_root = Path(research_root).resolve()
        self.allowed = {Path(p).resolve() for p in allowed}
        self.output = Path(output).resolve()
        self.env_root = Path(env_root).resolve()
        self.sidecar = None if sidecar is None else Path(sidecar).resolve()
        self.library_roots = {self.env_root}
        for name in ('stdlib','platstdlib','purelib','platlib'):
            value=sysconfig.get_path(name)
            if value:
                root=Path(value).resolve()
                if not self.research_root.is_relative_to(root):
                    self.library_roots.add(root)
        self.system_read_files={Path(p).resolve() for p in
            ('/proc/cpuinfo','/proc/meminfo','/proc/self/maps','/etc/os-release')}
        self.reads, self.denied = set(), []
        self.phase = 'warmup_or_main'
        self.phase_reads = {'warmup_or_main': set(), 'progressive': set()}
        # Exact runtime metadata; no parent directory is added to the allowlist.
        self.runtime_reads = {}
        self.absent_runtime_probes = set()
        self.runtime_scratch = None
        hf_version = Path('/root/.cache/huggingface/hub/version.txt')
        python_zip = Path(sys.base_prefix) / 'lib' / f'python{sys.version_info.major}{sys.version_info.minor}.zip'
        timezone = Path('/usr/share/zoneinfo/UTC')
        proc_stat = Path('/proc/stat')
        for item in runtime_read_permissions:
            path = Path(item['path'])
            if path not in (hf_version, python_zip, timezone, proc_stat) or str(path) in self.runtime_reads:
                raise PermissionError('Runtime metadata path not supported or duplicated')
            target = Path('/usr/share/zoneinfo/Etc/UTC') if path == timezone else path
            if path.resolve() != target or item.get('resolved') != str(target):
                raise PermissionError('Runtime metadata target changed')
            if path == python_zip:
                if item.get('state') != 'absent_probe' or str(path) not in sys.path:
                    raise PermissionError('ZIP permission must identify the absent interpreter search path')
                try:
                    path.lstat()
                except FileNotFoundError:
                    self.runtime_reads[str(path)] = {'state': 'absent_probe'}
                else:
                    raise PermissionError('Accepted absent interpreter ZIP path is now present')
                continue
            before = target.lstat()
            lexical = path.lstat()
            if not stat.S_ISREG(before.st_mode):
                raise PermissionError('Runtime metadata must resolve to a regular file')
            if path == timezone:
                if not path.is_symlink() or os.readlink(path) != 'Etc/UTC' or item.get('link') != 'Etc/UTC':
                    raise PermissionError('Timezone link identity changed')
            elif path.is_symlink():
                raise PermissionError('Unexpected runtime metadata symlink')
            if path == proc_stat:
                if (item.get('state') != 'proc_metadata_read_only'
                        or (before.st_dev, before.st_ino) != (item['device'], item['inode'])):
                    raise PermissionError('Kernel metadata identity changed')
                signature = (before.st_dev, before.st_ino, before.st_mode)
                lexical_signature = None
            else:
                if item.get('state') != 'regular_read_only' or before.st_size != item['size']:
                    raise PermissionError('Runtime file identity changed')
                payload = target.read_bytes()
                if digest(payload) != item['sha256'] or (path == hf_version and int(payload.decode('ascii')) < 1):
                    raise PermissionError('Runtime file content changed or requires migration')
                signature = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                lexical_signature = (lexical.st_dev, lexical.st_ino, lexical.st_mtime_ns, lexical.st_ctime_ns)
                after = target.lstat()
                if signature != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                    raise PermissionError('Runtime file changed during binding')
            self.runtime_reads[str(path)] = {'state': item['state'], 'target': target,
                                             'signature': signature, 'lexical_signature': lexical_signature}

    def prepare_runtime_directory(self):
        scratch = self.output.parent / ('runtime_' + self.output.name)
        if scratch.resolve() != scratch or not scratch.is_relative_to(self.research_root):
            raise PermissionError('Runtime scratch must be an isolated research-scope sibling')
        scratch.mkdir(parents=True, exist_ok=False)
        self.runtime_scratch = scratch
        for name in ('TMPDIR', 'TEMP', 'TMP'):
            os.environ[name] = str(scratch)

    def hook(self, event, args):
        if event in ('socket.connect', 'socket.connect_ex'):
            raise PermissionError('Offline execution only: network connection forbidden')
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1], args[2]
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if (p.name.lower() == 'test' or p.name.lower().startswith('test.')
                or '.secrets' in [part.lower() for part in p.parts]):
            self.denied.append(str(p))
            raise PermissionError('Test/secrets access forbidden on every filesystem root')
        if (p.is_relative_to(self.output) or p == self.sidecar or p == ROOT/'RUN_STOP.json'
                or (self.runtime_scratch is not None and p.is_relative_to(self.runtime_scratch))):
            return
        if writing:
            self.denied.append(str(p))
            raise PermissionError('Writes outside own run/sidecar/STOP are forbidden: ' + str(p))
        lexical = Path(os.fsdecode(args[0])).absolute()
        runtime = self.runtime_reads.get(str(lexical))
        if runtime is not None:
            if runtime['state'] == 'absent_probe':
                try:
                    lexical.lstat()
                except FileNotFoundError:
                    self.absent_runtime_probes.add(str(lexical))
                    return  # Keep native missing-file semantics; never create a ZIP.
                self.denied.append(str(lexical))
                raise PermissionError('Accepted absent interpreter ZIP path appeared')
            current = p.lstat()
            if runtime['state'] == 'proc_metadata_read_only':
                identity = (current.st_dev, current.st_ino, current.st_mode)
                lexical_ok = not lexical.is_symlink()
            else:
                identity = (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns, current.st_ctime_ns)
                link_stat = lexical.lstat()
                lexical_ok = ((link_stat.st_dev, link_stat.st_ino, link_stat.st_mtime_ns, link_stat.st_ctime_ns)
                              == runtime['lexical_signature'])
            if p != runtime['target'] or not lexical_ok or identity != runtime['signature']:
                self.denied.append(str(lexical))
                raise PermissionError('Bound runtime metadata changed after acceptance')
            self.reads.add(str(p))
            self.phase_reads[self.phase].add(str(p))
            return
        library_read = not writing and (any(p.is_relative_to(root) for root in self.library_roots)
                                        or p in self.system_read_files)
        if not writing and p.suffix == '.pyc' and p.parent.name == '__pycache__':
            library_read = library_read or p.parent.parent.joinpath(p.name.split('.')[0] + '.py') in self.allowed
        if writing or (p not in self.allowed and not library_read):
            self.denied.append(str(p))
            raise PermissionError('Input/phase boundary violation: ' + str(p))
        self.reads.add(str(p))
        self.phase_reads[self.phase].add(str(p))

    def install(self):
        sys.addaudithook(self.hook)

    def progressive(self, file_entry, step, receipt_path, mask_entry=None):
        if self.phase != 'warmup_or_main' or step != 200 or not Path(receipt_path).is_file():
            raise PermissionError('Progressive inputs require completed warm-up boundary')
        self.allowed.add(safe(file_entry['path']))
        if mask_entry is not None:
            self.allowed.add(safe(mask_entry['path']))
        self.phase = 'progressive'

    def record(self):
        return {'project_reads': sorted(self.reads), 'denied_accesses': self.denied,
                'phase_reads': {k: sorted(v) for k,v in self.phase_reads.items()},
                'read_allowlist_enforced': True, 'test_files_read': 0,
                'absent_runtime_probes': sorted(self.absent_runtime_probes),
                'runtime_scratch': str(self.runtime_scratch) if self.runtime_scratch is not None else None}
