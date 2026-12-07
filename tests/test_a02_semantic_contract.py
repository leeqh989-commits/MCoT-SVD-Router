import unittest
from types import SimpleNamespace
import numpy as np
from src.experiments.m13_experiment_runner import M13ExperimentRunner

class A02ContractTests(unittest.TestCase):
    def test_only_semantic_alpha_changes(self):
        r=object.__new__(M13ExperimentRunner)
        r.module_instances={'M9':object()}
        r._route_backbone_and_z=lambda q,i,log:('Qwen3-VL',np.array([0.2,0.1]),None,log)
        r._get_semantic_vector=lambda q:np.array([0.6,0.8])
        r._demo_query_coord=lambda q,z_route,m9:z_route
        r.demo_repository=SimpleNamespace()
        r.demo_top_k=3
        r.demo_weights={'alpha':0.4,'beta':0.3,'gamma':0.2,'delta':0.1,'kappa':0.5}
        calls=[]
        def retrieve(*args,**kwargs):
            calls.append((args,kwargs.copy()))
            return ['demo'],['demo']
        r._retrieve_demos=retrieve
        r._route_j(None,0,{})
        r._route_a02_no_sem(None,0,{})
        a,b=calls
        np.testing.assert_allclose(a[0][0],b[0][0])
        self.assertEqual(a[1].pop('alpha'),0.4)
        self.assertEqual(b[1].pop('alpha'),0.0)
        self.assertEqual(a[1],b[1])
        self.assertEqual(b[1]['gamma'],0.2)

if __name__=='__main__':unittest.main()
