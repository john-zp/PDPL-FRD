"""SetFit deployment-only exception; the original InputAudit is unchanged."""
import os
import stat
import sys

from access_audit import InputAudit


class BoundNullDevice:
    """Bind the exact standard Linux null device, never its parent directory."""
    REQUIRED = {'path', 'resolved', 'state', 'major', 'minor', 'device', 'inode', 'mode'}

    def __init__(self, binding):
        if (sys.platform != 'linux' or set(binding) != self.REQUIRED
                or binding['path'] != '/dev/null' or binding['resolved'] != '/dev/null'
                or binding['state'] != 'null_character_device'
                or (binding['major'], binding['minor']) != (1, 3)):
            raise PermissionError('Only an explicitly bound standard Linux /dev/null is permitted')
        self.binding = dict(binding)
        self.events = []
        self.verify()

    def verify(self):
        current = os.lstat('/dev/null')
        if (not stat.S_ISCHR(current.st_mode) or os.path.realpath('/dev/null') != '/dev/null'
                or (os.major(current.st_rdev), os.minor(current.st_rdev)) != (1, 3)
                or (current.st_dev, current.st_ino, current.st_mode)
                   != (self.binding['device'], self.binding['inode'], self.binding['mode'])):
            raise PermissionError('Bound /dev/null identity changed')

    def permit_open(self, mode, flags):
        event = {'path': '/dev/null', 'mode': mode, 'flags': flags, 'accepted': False}
        self.events.append(event)
        try:
            self.verify()
            if type(flags) is not int:
                raise PermissionError('Explicit integer /dev/null open flags are required')
            # CPython normalizes binary modes; pure-Python _pyio emits mode=None.
            # These are dill 0.3.8's rb, r, r+b and wb file-type probes only.
            base = flags & ~getattr(os, 'O_CLOEXEC', 0)
            modes = {
                os.O_RDONLY: (None, 'r', 'rb'),
                os.O_RDWR: (None, 'r+', 'r+b', 'rb+'),
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC: (None, 'w', 'wb'),
            }
            if base not in modes or mode not in modes[base]:
                raise PermissionError('/dev/null operation is outside the approved file-type probes')
        except (OSError, ValueError, TypeError) as exc:
            event['failure'] = type(exc).__name__
            raise PermissionError('Bound /dev/null access rejected') from exc
        event['accepted'] = True
        return bool(base & (os.O_WRONLY | os.O_RDWR))


class SetFitInputAudit(InputAudit):
    """Add one device capability; all other accesses use the existing guard."""
    def __init__(self, *args, null_device_permission, **kwargs):
        super().__init__(*args, **kwargs)
        self.null_device = BoundNullDevice(null_device_permission)

    def hook(self, event, args):
        if (event == 'open' and isinstance(args[0], (str, bytes, os.PathLike))
                and os.fsdecode(args[0]) == '/dev/null'):
            try:
                writing = self.null_device.permit_open(args[1], args[2])
            except PermissionError:
                self.denied.append('/dev/null')
                raise
            if not writing or (args[2] & os.O_RDWR):
                self.reads.add('/dev/null')
                self.phase_reads[self.phase].add('/dev/null')
            return
        return super().hook(event, args)

    def record(self):
        result = super().record()
        result['runtime_device_binding'] = dict(self.null_device.binding)
        result['runtime_device_accesses'] = list(self.null_device.events)
        return result
