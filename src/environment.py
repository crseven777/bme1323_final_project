import importlib.metadata as meta
import platform
import sys
import time
from .common import ROOT, command, dump

def diagnose(tag='current'):
    import torch
    report = {'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'python': sys.version,
              'executable': sys.executable, 'architecture': platform.machine(),
              'platform': platform.platform(), 'mps_built': torch.backends.mps.is_built(),
              'mps_available': torch.backends.mps.is_available(),
              'hardware': command(['system_profiler', 'SPHardwareDataType', 'SPDisplaysDataType']),
              'sysctl_memory': command(['sysctl', '-n', 'hw.memsize']),
              'swap': command(['sysctl', 'vm.swapusage']),
              'memory_pressure': command(['memory_pressure', '-Q']),
              'translation': command(['sysctl', '-n', 'sysctl.proc_translated']),
              'versions': {}}
    for package in ['torch', 'torchvision', 'timm', 'medmnist', 'numpy', 'scipy',
                    'scikit-learn', 'pandas', 'matplotlib', 'pillow', 'pyyaml', 'psutil']:
        try:
            report['versions'][package] = meta.version(package)
        except meta.PackageNotFoundError:
            report['versions'][package] = 'unavailable'
    # Retain hardware specifications without publishing device identifiers.
    report['hardware']['stdout'] = '\n'.join(line for line in report['hardware']['stdout'].splitlines()
        if not any(key in line for key in ['Serial Number', 'Hardware UUID', 'Provisioning UDID']))
    try:
        x = torch.randn(8, 8, device='mps', requires_grad=True)
        x.square().mean().backward()
        torch.mps.synchronize()
        report['mps_tensor_backward'] = {'passed': bool(torch.isfinite(x.grad).all().item()),
                                       'device': str(x.device)}
    except Exception as e:
        report['mps_tensor_backward'] = {'passed': False, 'error': repr(e)}
    dump(ROOT / f'outputs/audit/environment_{tag}.json', report)
    dump(ROOT / 'outputs/audit/environment_report.json', report)
    print({k: report[k] for k in ['architecture', 'mps_built', 'mps_available', 'mps_tensor_backward']}, flush=True)
    return report
