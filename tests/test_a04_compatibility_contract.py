import unittest
from types import SimpleNamespace
import numpy as np
from src.experiments.m13_experiment_runner import M13ExperimentRunner

class A04ContractTests(unittest.TestCase):
    def test_only_kappa_changes(self):
        r = object.__new__(M13ExperimentRunner)
        r.module_instances = {'M9':object()}
        r._route_backbone_and_z = lambda q,i,log: ('Qwen3-VL',np.array([0.2,0.1]),None,log)
        r._get_semantic_vector = lambda q: np.array([1.0,0.0])
        r._demo_query_coord = lambda q,z_route,m9: z_route
        r.demo_repository = SimpleNamespace()
        r.demo_top_k = 3
        r.demo_weights = {'alpha':0.3,'beta':0.5,'gamma':0.1,'delta':0.1,'kappa':0.1}
        calls = []
        def retrieve(*args,**kwargs):
            calls.append(kwargs.copy())
            return ['demo'],['demo']
        r._retrieve_demos = retrieve
        j = r._route_j(None,0,{})
        a04 = r._route_a04_kappa0(None,0,{})
        self.assertEqual(j[:3],a04[:3])
        left,right = calls
        self.assertEqual(left.pop('kappa'),0.1)
        self.assertEqual(right.pop('kappa'),0.0)
        self.assertEqual(left,right)
        self.assertEqual(a04[3]['demo_compatibility_weight'],0.0)

if __name__ == '__main__': unittest.main()
