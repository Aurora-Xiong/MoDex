#!/usr/bin/env python3
"""Apply the recorded optional-IndustReal import patch to an external checkout."""
import argparse
from pathlib import Path
import subprocess

p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkout',type=Path);a=p.parse_args()
root=a.checkout.resolve()
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
if commit!='aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3':raise SystemExit('Unexpected IsaacGymEnvs commit: '+commit)
f=root/'isaacgymenvs/tasks/__init__.py';s=f.read_text()
if '_INDUSTREAL_AVAILABLE' in s:print('Patch already present');raise SystemExit(0)
old='from .industreal.industreal_task_pegs_insert import IndustRealTaskPegsInsert\nfrom .industreal.industreal_task_gears_insert import IndustRealTaskGearsInsert'
assert old in s
s=s.replace(old,'try:\n    from .industreal.industreal_task_pegs_insert import IndustRealTaskPegsInsert\n    from .industreal.industreal_task_gears_insert import IndustRealTaskGearsInsert\n    _INDUSTREAL_AVAILABLE = True\nexcept ImportError:\n    _INDUSTREAL_AVAILABLE = False')
for line in ['    "IndustRealTaskPegsInsert": IndustRealTaskPegsInsert,\n','    "IndustRealTaskGearsInsert": IndustRealTaskGearsInsert,\n']:s=s.replace(line,'')
s+='\nif _INDUSTREAL_AVAILABLE:\n    isaacgym_task_map["IndustRealTaskPegsInsert"] = IndustRealTaskPegsInsert\n    isaacgym_task_map["IndustRealTaskGearsInsert"] = IndustRealTaskGearsInsert\n'
f.write_text(s);print('Applied optional IndustReal import patch')
