"""Execute the coherent internal study in order; fail closed at scientific gates."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
steps=[
 [sys.executable,'experiments/coverage_audit.py'],
 [sys.executable,'-m','pytest','-q'],
 [sys.executable,'experiments/theory_audit.py'],
 [sys.executable,'experiments/p0_validate.py','--require-rware'],
 [sys.executable,'experiments/calibration_design_check.py'],
 ['bash','scripts/run_phase_a.sh'],
 ['bash','scripts/run_phase_b.sh'],
 ['bash','scripts/run_phase_c.sh'],
 [sys.executable,'analysis/generalization_report.py'],
 [sys.executable,'analysis/paper_outputs.py']]
for command in steps:
 print('RUN',command,flush=True)
 subprocess.run(command,cwd=ROOT,check=True)
 if command == ['bash','scripts/run_phase_a.sh']:
  raise SystemExit('STOP: verify five faithful external baselines before RQ2/RQ3; implementations are incomplete.')
print('Internal study finished. Consult baseline_registry.json: external baseline completeness is a separate submission requirement.')
