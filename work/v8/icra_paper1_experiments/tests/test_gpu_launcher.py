"""Scheduler/control-flow tests. No simulated scientific observations."""
import ast
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('gpu_launcher',ROOT/'scripts/parallel_seeds.py')
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
class GpuExecutionTests(unittest.TestCase):
 def test_visibility_mask(self):
  with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'GPU-a,GPU-b'},clear=True):
   self.assertEqual(launcher.detect_gpu_ids(),['GPU-a','GPU-b'])
 def test_visibility_cannot_be_widened(self):
  with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'2','GPU_IDS':'0'},clear=True):
   with self.assertRaises(RuntimeError):launcher.detect_gpu_ids()
 def test_disabled_gpu_fails(self):
  with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'-1'},clear=True):
   with self.assertRaises(RuntimeError):launcher.detect_gpu_ids()
 def test_two_slots_per_gpu_under_uneven_completion(self):
  active={'a':0,'b':0};peak={'a':0,'b':0};lock=threading.Lock();seen=[]
  def fake_run(cmd,**kw):
   gpu=kw['env']['CUDA_VISIBLE_DEVICES'];seed=int(cmd[-1])
   with lock:
    active[gpu]+=1;peak[gpu]=max(peak[gpu],active[gpu]);seen.append(seed)
   time.sleep(.025 if seed%3==0 else .005)
   with lock:active[gpu]-=1
   return types.SimpleNamespace(returncode=0)
  with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'a,b'},clear=True),patch.object(sys,'argv',['parallel_seeds.py','--seeds',','.join(map(str,range(12))),'--log-dir',d,'--','worker','{seed}']),patch.object(launcher.subprocess,'run',side_effect=fake_run):
   launcher.main()
  self.assertEqual(sorted(seen),list(range(12)));self.assertEqual(peak,{'a':2,'b':2});self.assertEqual(active,{'a':0,'b':0})
 def test_training_and_eval_refuse_cpu_fallback(self):
  for file,name in [('trainer.py','_device_from_cfg'),('evaluate.py','_device')]:
   tree=ast.parse((ROOT/'src/icra_privacy'/file).read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
   fn.returns=None
   for arg in fn.args.args:arg.annotation=None
   fake=types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:False),device=lambda value:value)
   scope={'torch':fake};exec(compile(ast.Module(body=[fn],type_ignores=[]),file,'exec'),scope)
   with self.assertRaises(RuntimeError):scope[name]({'training':{'device':'cuda'}})
   with self.assertRaises(RuntimeError):scope[name]({'training':{'device':'cpu'}})
   fake.cuda.is_available=lambda:True
   self.assertEqual(scope[name]({'training':{'device':'cuda'}}),'cuda')
if __name__=='__main__':unittest.main()
