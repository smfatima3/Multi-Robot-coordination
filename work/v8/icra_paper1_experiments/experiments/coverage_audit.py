from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
required={
"mathematical audit":"experiments/theory_audit.py",
"operating domain":"experiments/surrogate_domain_audit.py",
"single-layer diagnosis":"experiments/phase_a_single_layer.py",
"joint allocation surface":"experiments/phase_a_allocation_surface.py",
"allocation and lambda factorial, scheduling":"experiments/phase_a_mechanism_controls.py",
"main comparison":"experiments/phase_b_frontier.py",
"frozen benchmark shifts":"experiments/phase_c_generalization.py",
"complete paired statistics":"analysis/confirmatory_report.py",
"final figures and tables":"analysis/paper_outputs.py"}
status={name:(ROOT/path).exists() for name,path in required.items()}
registry=json.loads((ROOT/"configs/baseline_registry.json").read_text())
out={"script_presence":status,"recent_baselines":registry,"submission_ready":False,
"missing_evidence":["operating-domain and joint-fit validation","five verified recent baseline implementations and results","full runtime regression/integration validation","completed primary and transfer results"]}
path=ROOT/"results/audit/coverage.json";path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if not all(status.values()): raise SystemExit("Required script missing")
