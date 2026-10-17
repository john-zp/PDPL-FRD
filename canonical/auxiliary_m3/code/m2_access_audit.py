"""M2 deployment-only narrowing of the previously accepted null-device guard."""
import os
from setfit_access_audit import SetFitInputAudit


class M2InputAudit(SetFitInputAudit):
    def __init__(self, *args, null_open_operations, **kwargs):
        if not null_open_operations or any(set(x) != {'mode', 'flags'} for x in null_open_operations):
            raise PermissionError('Explicit observed /dev/null operations are required')
        self.null_open_operations = {(x['mode'], x['flags']) for x in null_open_operations}
        if len(self.null_open_operations) != len(null_open_operations):
            raise PermissionError('Duplicate /dev/null operations')
        for mode, flags in self.null_open_operations:
            if mode not in (None, 'r', 'rb', 'r+', 'r+b', 'rb+', 'w', 'wb') or type(flags) is not int:
                raise PermissionError('Invalid null-device operation binding')
        super().__init__(*args, **kwargs)

    def hook(self, event, args):
        if (event == 'open' and isinstance(args[0], (str, bytes, os.PathLike))
                and os.fsdecode(args[0]) == '/dev/null'
                and (args[1], args[2]) not in self.null_open_operations):
            self.denied.append('/dev/null')
            raise PermissionError('/dev/null operation differs from the observed runtime call')
        return super().hook(event, args)

    def record(self):
        result = super().record()
        result['runtime_device_allowed_operations'] = [
            {'mode': mode, 'flags': flags}
            for mode, flags in sorted(self.null_open_operations, key=repr)]
        return result
