"""Scientific contract checks that run before any GPU prediction."""
from pathlib import Path
import ast, importlib.util, json, tempfile, unittest
import planar

class ContractChecks(unittest.TestCase):
    def test_model_axis_definition_is_not_native_axis_guessing(self):
        self.assertEqual(planar.planned_axes([4.4,1.09375,1.09375], [0,1,2]), ((0,1,2),(1,2)))
        self.assertEqual(planar.planned_axes([2.5,.802734,.802734], [0,1,2]), ((0,1,2),(1,2)))
        for spacing, axes in [([1,1,1],[0,1,2]),([1,4,1],[0,1,2]),([4,1,1],[1,2]),([0,1,1],[0,1,2])]:
            with self.assertRaises(ValueError): planar.planned_axes(spacing,axes)

    def test_checkpoint_identity_and_duplicates_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);p=root/'one/control/checkpoint_final.pth';p.parent.mkdir(parents=True);p.write_bytes(b'fixed model')
            protocol={'checkpoint_path_suffix':'control/checkpoint_final.pth','checkpoint_sha256':planar.sha(p)}
            self.assertEqual(planar.model_path(root,protocol),p)
            p.write_bytes(b'wrong model')
            with self.assertRaises(ValueError):planar.model_path(root,protocol)
            p.write_bytes(b'fixed model');q=root/'two/control/checkpoint_final.pth';q.parent.mkdir(parents=True);q.write_bytes(p.read_bytes())
            with self.assertRaises(ValueError):planar.model_path(root,protocol)

    def test_no_training_entry_point_is_called(self):
        tree=ast.parse((planar.HERE/'planar.py').read_text())
        forbidden={'train','run_training','train_until','train_step','on_train_start','on_train_end'}
        calls={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
        self.assertFalse(calls & forbidden)

    def test_original_ct_and_mri_gates_and_membership_are_retained(self):
        ct=json.loads((planar.HERE/'protocols/CT.json').read_text());mri=json.loads((planar.HERE/'protocols/MRI.json').read_text())
        self.assertEqual(ct['validation_cases'],75);self.assertEqual(mri['validation_cases'],100)
        self.assertEqual(ct['gate'],{'complete_exact_75_case_accounting':True,'nonfinite_or_missing_endpoint':'NOT_EVALUABLE; retain failure, no exclusion','mean_dice_change_min':.005,'mean_recall_change_min':.005,'mean_false_positive_volume_ml_change_max':0,'mean_hd95_mm_change_max':0,'fixed_low_recall_group_mean_recall_change_min':0})
        self.assertEqual(mri['promotion_gate'],{'mean_paired_dice_delta_min':.005,'mean_recall_delta_min':-.005,'mean_precision_delta_min':-.005,'macro_source_dice_delta_min':0.,'mean_hd95_increase_mm_max':1.,'any_source_mean_dice_delta_min':-.02,'additional_empty_predictions_max':0,'complete_pairs_required':100})
        splits=json.loads((planar.HERE/'vendor_mri/anchors/splits_final.json').read_text())
        self.assertEqual(len(splits[0]['val']),100);self.assertFalse(set(splits[0]['train']) & set(splits[0]['val']))
        for protocol in (ct,mri):
            self.assertEqual(protocol['protected_cases_used'],0);self.assertFalse(protocol['training_started'])
            self.assertEqual(protocol['control_axes'],[0,1,2]);self.assertEqual(protocol['candidate_axes'],[1,2])

if __name__=='__main__':
    unittest.main(verbosity=2)
