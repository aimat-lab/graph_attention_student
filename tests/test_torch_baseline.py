"""
Unittests for ``torch.baseline``: the global baseline that is fitted from named global properties.
"""
import json
import warnings
import zipfile

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from visual_graph_datasets.processing.generic import GenericProcessing
from visual_graph_datasets.processing.molecules import MoleculeProcessing
from visual_graph_datasets.processing.properties import GlobalPropertyError
from visual_graph_datasets.processing.properties import global_property

from graph_attention_student.torch.baseline import BaselineError
from graph_attention_student.torch.baseline import BaselineWarning
from graph_attention_student.torch.baseline import GlobalBaseline
from graph_attention_student.torch.baseline import import_object
from graph_attention_student.torch.baseline import is_importable


class CustomProcessing(MoleculeProcessing):
    """
    A Processing subclass that is importable (it is defined at the top level of this test module).
    """

    @global_property('num_methyl', 'Number of methyl groups', needs='repr')
    def num_methyl(self, ctx) -> float:
        from rdkit import Chem
        return len(ctx.value.GetSubstructMatches(Chem.MolFromSmarts('[CH3]')))


class NanProcessing(GenericProcessing):
    """
    An importable Processing whose property is not finite for graphs of three nodes.
    """

    @global_property('nan_for_three_nodes', 'Not finite for graphs of three nodes')
    def nan_for_three_nodes(self, ctx) -> float:
        return float('nan') if ctx.nx.number_of_nodes() == 3 else 1.0


def molecule_graphs(count: int = 80, seed: int = 0, noise: float = 0.0):
    """
    Molecule graph dicts whose label is a known function of two global properties:
    ``2 * heavy_atoms + 0.5 * count_O`` plus optional noise.
    """
    rng = np.random.default_rng(seed)
    pool = []
    for n in range(1, 12):
        chain = 'C' * n
        pool += [chain, chain + 'O', chain + 'N', chain + 'Cl', 'c1ccccc1' + chain, 'OC(=O)' + chain, 'O' + chain + 'O']
    pool = [pool[i] for i in rng.permutation(len(pool))[:count]]

    processing = MoleculeProcessing()
    graphs = []
    for smiles in pool:
        graph = processing.process(smiles)
        values = processing.global_properties(graph, ['heavy_atoms', 'count_O'])
        graph['graph_labels'] = np.array([2.0 * values[0] + 0.5 * values[1] + noise * rng.normal()])
        graphs.append(graph)
    return processing, graphs


class TestConstruction:

    def test_unknown_property_suggests_close_names(self):
        processing = MoleculeProcessing()
        with pytest.raises(BaselineError, match="Did you mean 'crippen_logp'"):
            GlobalBaseline(['crippen_lgp'], Ridge(), processing)

    def test_regressor_class_instead_of_instance_is_rejected(self):
        with pytest.raises(BaselineError, match='instance'):
            GlobalBaseline(['heavy_atoms'], Ridge, MoleculeProcessing())

    def test_empty_and_duplicate_property_lists_are_rejected(self):
        with pytest.raises(BaselineError):
            GlobalBaseline([], Ridge(), MoleculeProcessing())
        with pytest.raises(BaselineError, match='unique'):
            GlobalBaseline(['heavy_atoms', 'heavy_atoms'], Ridge(), MoleculeProcessing())

    def test_processing_without_global_properties_is_rejected(self):
        with pytest.raises(BaselineError, match='global properties'):
            GlobalBaseline(['heavy_atoms'], Ridge(), object())

    def test_given_regressor_is_not_modified_by_fitting(self):
        processing, graphs = molecule_graphs()
        regressor = Ridge()
        GlobalBaseline(['heavy_atoms'], regressor, processing).fit(graphs)
        assert not hasattr(regressor, 'coef_')


class TestFitAndPredict:

    def test_recovers_a_known_relation(self):
        processing, graphs = molecule_graphs()
        baseline = GlobalBaseline(['heavy_atoms', 'count_O'], LinearRegression(), processing)
        report = baseline.fit(graphs[:60], graphs[60:])
        assert report['train']['r2'] == pytest.approx(1.0, abs=1e-9)
        assert report['val']['r2'] == pytest.approx(1.0, abs=1e-9)
        assert report['std_ratio'] is not None
        prediction = baseline.predict(graphs[60:])
        assert prediction.shape == (len(graphs) - 60, 1)
        expected = np.array([g['graph_labels'] for g in graphs[60:]])
        assert np.allclose(prediction, expected)

    def test_report_contents(self):
        processing, graphs = molecule_graphs(noise=0.5)
        baseline = GlobalBaseline(['heavy_atoms'], Ridge(), processing)
        report = baseline.fit(graphs[:60], graphs[60:])
        assert report['properties'] == ['heavy_atoms']
        assert report['train']['n'] == 60 and report['val']['n'] == len(graphs) - 60
        assert set(report['train']) == {'n', 'r2', 'mae', 'residual_std', 'target_std'}
        assert baseline.fit_report is report
        json.dumps(report, allow_nan=False)

    def test_only_the_training_graphs_are_used_for_fitting(self):
        class Spy(LinearRegression):
            def fit(self, X, y, *args, **kwargs):
                self.n_fit_ = len(X)
                return super().fit(X, y, *args, **kwargs)

        processing, graphs = molecule_graphs()
        for scale in (True, False):
            baseline = GlobalBaseline(['heavy_atoms'], Spy(), processing, scale=scale)
            baseline.fit(graphs[:50], graphs[50:])
            fitted = baseline.model.regressor_[-1] if scale else baseline.model
            assert fitted.n_fit_ == 50

    def test_scaling_makes_a_neural_regressor_usable(self):
        processing, graphs = molecule_graphs(noise=0.1)
        regressor = MLPRegressor(hidden_layer_sizes=(16,), alpha=1.0, max_iter=3000, random_state=0)
        report = GlobalBaseline(['heavy_atoms', 'count_O'], regressor, processing).fit(graphs[:60], graphs[60:])
        assert report['val']['r2'] > 0.95

    def test_predict_before_fit_fails(self):
        processing, graphs = molecule_graphs(count=10)
        with pytest.raises(BaselineError, match='fitted'):
            GlobalBaseline(['heavy_atoms'], Ridge(), processing).predict(graphs)

    def test_predict_of_no_graphs_has_shape_zero_by_one(self):
        processing, graphs = molecule_graphs()
        baseline = GlobalBaseline(['heavy_atoms'], Ridge(), processing)
        baseline.fit(graphs)
        assert baseline.predict([]).shape == (0, 1)

    def test_several_targets_are_rejected(self):
        processing, graphs = molecule_graphs(count=10)
        for graph in graphs:
            graph['graph_labels'] = np.array([1.0, 2.0])
        with pytest.raises(BaselineError, match='single target'):
            GlobalBaseline(['heavy_atoms'], Ridge(), processing).fit(graphs)

    def test_constant_targets_are_rejected(self):
        processing, graphs = molecule_graphs(count=10)
        for graph in graphs:
            graph['graph_labels'] = np.array([1.0])
        with pytest.raises(BaselineError, match='constant'):
            GlobalBaseline(['heavy_atoms'], Ridge(), processing).fit(graphs)

    def test_a_non_finite_property_names_graph_and_property(self):
        rng = np.random.default_rng(0)
        graphs = []
        for n in (2, 3, 4, 5, 6):
            graphs.append({
                'node_indices': np.arange(n), 'node_attributes': np.zeros((n, 1)),
                'edge_indices': np.array([[i, i + 1] for i in range(n - 1)] + [[i + 1, i] for i in range(n - 1)]),
                'edge_attributes': np.zeros((2 * (n - 1), 1)), 'graph_labels': rng.normal(size=1),
            })
        baseline = GlobalBaseline(['num_nodes', 'nan_for_three_nodes'], Ridge(), NanProcessing())
        with pytest.raises(BaselineError, match='property "nan_for_three_nodes" is not finite for graph 1'):
            baseline.fit(graphs)

    def test_missing_graph_repr_raises_the_property_error(self):
        processing, graphs = molecule_graphs(count=10)
        baseline = GlobalBaseline(['heavy_atoms'], Ridge(), processing)
        baseline.fit(graphs)
        del graphs[0]['graph_repr']
        with pytest.raises(GlobalPropertyError, match='graph 0'):
            baseline.predict(graphs)


class TestOverfitWarning:

    def test_a_memorising_regressor_triggers_the_warning(self):
        processing, graphs = molecule_graphs(noise=3.0)
        baseline = GlobalBaseline(['heavy_atoms', 'count_O', 'num_rings'], KNeighborsRegressor(n_neighbors=1),
                                  processing)
        with pytest.warns(BaselineWarning, match='overfits'):
            report = baseline.fit(graphs[:40], graphs[40:])
        assert report['warnings'] and report['std_ratio'] > baseline.std_ratio_warn

    def test_a_regularised_regressor_is_silent(self):
        processing, graphs = molecule_graphs(noise=3.0)
        baseline = GlobalBaseline(['heavy_atoms', 'count_O'], Ridge(alpha=1.0), processing)
        with warnings.catch_warnings():
            warnings.simplefilter('error', BaselineWarning)
            report = baseline.fit(graphs[:40], graphs[40:])
        assert report['warnings'] == []

    def test_no_validation_graphs_means_no_ratio(self):
        processing, graphs = molecule_graphs()
        report = GlobalBaseline(['heavy_atoms'], Ridge(), processing).fit(graphs)
        assert 'val' not in report and 'std_ratio' not in report

    def test_the_threshold_is_a_parameter(self):
        processing, graphs = molecule_graphs(noise=3.0)
        baseline = GlobalBaseline(['heavy_atoms'], Ridge(), processing, std_ratio_warn=0.01)
        with pytest.warns(BaselineWarning):
            baseline.fit(graphs[:40], graphs[40:])


class TestSavingAndLoading:

    def fitted(self, **kwargs):
        processing, graphs = molecule_graphs(noise=0.3)
        baseline = GlobalBaseline(['heavy_atoms', 'count_O'], Ridge(alpha=0.1), processing, **kwargs)
        baseline.fit(graphs[:60], graphs[60:])
        return baseline, graphs

    def test_standalone_file_round_trips(self, tmp_path):
        baseline, graphs = self.fitted()
        path = str(tmp_path / 'baseline.zip')
        baseline.save(path)
        loaded = GlobalBaseline.load(path)
        assert loaded.properties == baseline.properties
        assert loaded.is_fitted and loaded.fit_report == baseline.fit_report
        assert np.array_equal(loaded.predict(graphs), baseline.predict(graphs))

    def test_the_files_are_readable(self, tmp_path):
        baseline, _ = self.fitted()
        path = str(tmp_path / 'baseline.zip')
        baseline.save(path)
        with zipfile.ZipFile(path) as archive:
            assert sorted(archive.namelist()) == ['baseline.json', 'regressor.joblib']
            spec = json.loads(archive.read('baseline.json'))
        assert spec['properties'] == ['heavy_atoms', 'count_O']
        assert spec['processing'] == 'visual_graph_datasets.processing.molecules:MoleculeProcessing'
        assert spec['regressor'] == 'Ridge' and spec['scale'] is True
        assert set(spec['versions']) == {'sklearn', 'visual_graph_datasets'}
        assert spec['fit_report']['train']['n'] == 60

    def test_baseline_inside_a_checkpoint_like_archive_is_found(self, tmp_path):
        baseline, graphs = self.fitted()
        path = str(tmp_path / 'model.ckpt')
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('model/data.pkl', b'not a real checkpoint')
            baseline.write_to(archive, prefix='model/baseline/')
        loaded = GlobalBaseline.load(path)
        assert np.array_equal(loaded.predict(graphs), baseline.predict(graphs))

    def test_a_file_without_baseline_is_reported(self, tmp_path):
        path = str(tmp_path / 'other.zip')
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('model/data.pkl', b'x')
        with pytest.raises(BaselineError, match='no baseline'):
            GlobalBaseline.load(path)

    def test_unfitted_baseline_cannot_be_saved(self, tmp_path):
        processing, _ = molecule_graphs(count=5)
        with pytest.raises(BaselineError, match='fitted'):
            GlobalBaseline(['heavy_atoms'], Ridge(), processing).save(str(tmp_path / 'b.zip'))

    def test_scale_false_round_trips(self, tmp_path):
        baseline, graphs = self.fitted(scale=False)
        baseline.save(str(tmp_path / 'b.zip'))
        loaded = GlobalBaseline.load(str(tmp_path / 'b.zip'))
        assert loaded.scale is False
        assert np.array_equal(loaded.predict(graphs), baseline.predict(graphs))

    def test_a_loaded_baseline_can_be_saved_again(self, tmp_path):
        baseline, graphs = self.fitted()
        baseline.save(str(tmp_path / 'a.zip'))
        loaded = GlobalBaseline.load(str(tmp_path / 'a.zip'))
        loaded.save(str(tmp_path / 'b.zip'))
        again = GlobalBaseline.load(str(tmp_path / 'b.zip'))
        assert np.array_equal(again.predict(graphs), baseline.predict(graphs))

    def test_a_version_mismatch_warns(self, tmp_path):
        baseline, _ = self.fitted()
        path = str(tmp_path / 'baseline.zip')
        baseline.save(path)
        edited = str(tmp_path / 'edited.zip')
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(edited, 'w') as target:
            for name in source.namelist():
                content = source.read(name)
                if name == 'baseline.json':
                    spec = json.loads(content)
                    spec['versions']['sklearn'] = '0.0.1'
                    content = json.dumps(spec)
                target.writestr(name, content)
        with pytest.warns(BaselineWarning, match='sklearn 0.0.1'):
            GlobalBaseline.load(edited)

    def test_an_unsupported_format_version_is_rejected(self, tmp_path):
        baseline, _ = self.fitted()
        path = str(tmp_path / 'baseline.zip')
        baseline.save(path)
        edited = str(tmp_path / 'edited.zip')
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(edited, 'w') as target:
            for name in source.namelist():
                content = source.read(name)
                if name == 'baseline.json':
                    content = json.dumps({**json.loads(content), 'format_version': 99})
                target.writestr(name, content)
        with pytest.raises(BaselineError, match='format version'):
            GlobalBaseline.load(edited)

    def test_an_explicit_processing_overrides_the_stored_class(self, tmp_path):
        baseline, graphs = self.fitted()
        baseline.save(str(tmp_path / 'b.zip'))
        processing = MoleculeProcessing()
        loaded = GlobalBaseline.load(str(tmp_path / 'b.zip'), processing=processing)
        assert loaded.processing is processing


class TestProcessingClassResolution:

    def test_an_importable_subclass_is_stored_by_its_own_path(self, tmp_path):
        processing = CustomProcessing()
        graphs = [processing.process(s) for s in ('CC', 'CCC', 'CCCC', 'CC(C)C', 'CCO')]
        for i, graph in enumerate(graphs):
            graph['graph_labels'] = np.array([float(i)])
        baseline = GlobalBaseline(['num_methyl', 'heavy_atoms'], Ridge(), processing)
        baseline.fit(graphs)
        assert baseline.to_spec()['processing'] == f'{__name__}:CustomProcessing'
        baseline.save(str(tmp_path / 'b.zip'))
        loaded = GlobalBaseline.load(str(tmp_path / 'b.zip'))
        assert isinstance(loaded.processing, CustomProcessing)
        assert np.array_equal(loaded.predict(graphs), baseline.predict(graphs))

    def test_a_local_subclass_falls_back_to_its_importable_base_if_that_is_enough(self):
        class Local(MoleculeProcessing):
            pass

        baseline = GlobalBaseline(['heavy_atoms'], Ridge(), Local())
        assert baseline.processing_class is MoleculeProcessing

    def test_a_property_that_only_a_local_subclass_has_is_rejected(self):
        class Local(MoleculeProcessing):
            @global_property('num_triple_bonds', 'Number of triple bonds', needs='repr')
            def num_triple_bonds(self, ctx):
                return 0.0

        with pytest.raises(BaselineError, match='cannot be imported by name'):
            GlobalBaseline(['num_triple_bonds'], Ridge(), Local())

    def test_a_replaced_property_in_a_local_subclass_is_rejected(self):
        class Local(MoleculeProcessing):
            @global_property('heavy_atoms', 'Doubled', needs='repr')
            def heavy_atoms(self, ctx):
                return 2.0 * ctx.value.GetNumHeavyAtoms()

        with pytest.raises(BaselineError, match='cannot be imported by name'):
            GlobalBaseline(['heavy_atoms'], Ridge(), Local())

    def test_is_importable(self):
        assert is_importable(MoleculeProcessing)
        assert is_importable(CustomProcessing)

        class Local:
            pass

        assert not is_importable(Local)


class TestFromSpec:

    def test_regressor_given_by_import_path(self):
        spec = {'properties': ['heavy_atoms'], 'regressor': 'sklearn.linear_model.Ridge',
                'regressor_kwargs': {'alpha': 3.0}, 'std_ratio_warn': 1.1, 'scale': False}
        baseline = GlobalBaseline.from_spec(spec, MoleculeProcessing())
        assert isinstance(baseline.regressor, Ridge) and baseline.regressor.alpha == 3.0
        assert baseline.std_ratio_warn == 1.1 and baseline.scale is False

    def test_colon_form_of_the_import_path(self):
        spec = {'properties': ['num_nodes'], 'regressor': 'sklearn.neural_network:MLPRegressor',
                'regressor_kwargs': {'hidden_layer_sizes': [8, 8]}}
        baseline = GlobalBaseline.from_spec(spec, GenericProcessing())
        assert isinstance(baseline.regressor, MLPRegressor)

    def test_regressor_instance_is_accepted(self):
        baseline = GlobalBaseline.from_spec({'properties': ['num_nodes'], 'regressor': Ridge()}, GenericProcessing())
        assert isinstance(baseline.regressor, Ridge)

    def test_unknown_and_missing_keys_are_rejected(self):
        with pytest.raises(BaselineError, match='unknown keys'):
            GlobalBaseline.from_spec({'properties': ['num_nodes'], 'regressor': Ridge(), 'features': 'x'},
                                     GenericProcessing())
        with pytest.raises(BaselineError, match='needs the key "regressor"'):
            GlobalBaseline.from_spec({'properties': ['num_nodes']}, GenericProcessing())

    def test_kwargs_with_an_instance_are_rejected(self):
        with pytest.raises(BaselineError, match='import path'):
            GlobalBaseline.from_spec({'properties': ['num_nodes'], 'regressor': Ridge(), 'regressor_kwargs': {'alpha': 1}},
                                     GenericProcessing())

    def test_import_object_errors_are_clear(self):
        with pytest.raises(BaselineError, match='cannot import'):
            import_object('sklearn.linear_model.NotThere')
        assert import_object('sklearn.linear_model:Ridge') is Ridge


class TestPickling:
    """
    A dataloader with worker processes pickles its dataset, and with it the baseline.
    """

    def test_fitted_baseline_survives_pickle_and_deepcopy(self):
        import copy
        import pickle
        processing, graphs = molecule_graphs(noise=0.3)
        baseline = GlobalBaseline(['heavy_atoms', 'count_O'], Ridge(alpha=0.1), processing)
        baseline.fit(graphs[:60], graphs[60:])
        for restored in (pickle.loads(pickle.dumps(baseline)), copy.deepcopy(baseline)):
            assert restored.properties == baseline.properties and restored.fit_report == baseline.fit_report
            assert np.array_equal(restored.predict(graphs), baseline.predict(graphs))

    def test_unfitted_baseline_survives_pickle(self):
        import pickle
        processing, graphs = molecule_graphs(count=20)
        restored = pickle.loads(pickle.dumps(GlobalBaseline(['heavy_atoms'], Ridge(alpha=2.0), processing, scale=False)))
        assert not restored.is_fitted and restored.scale is False and restored.regressor.alpha == 2.0
        restored.fit(graphs)
        assert restored.predict(graphs).shape == (20, 1)


class TestExperimentHelpers:

    def test_fit_baseline_from_spec_fits_and_logs(self):
        from graph_attention_student.torch.baseline import fit_baseline_from_spec
        processing, graphs = molecule_graphs(noise=0.3)
        lines = []
        baseline = fit_baseline_from_spec(
            {'properties': ['heavy_atoms', 'count_O'], 'regressor': 'sklearn.linear_model.Ridge'},
            processing, graphs[:60], graphs[60:], log=lines.append,
        )
        assert baseline.is_fitted
        assert any('train: R2' in line for line in lines) and any('val: R2' in line for line in lines)

    def test_load_dataset_processing_needs_a_process_file(self, tmp_path):
        from graph_attention_student.torch.baseline import load_dataset_processing
        with pytest.raises(BaselineError, match='process.py'):
            load_dataset_processing(str(tmp_path))

    def test_load_dataset_processing_reads_the_shipped_class(self):
        from graph_attention_student.torch.baseline import load_dataset_processing
        import os
        path = '/media/ssd2/.visual_graph_datasets/datasets/qm9_sub25k'
        if not os.path.exists(path):
            pytest.skip('the QM9 test dataset is not available')
        processing = load_dataset_processing(path)
        assert 'heavy_atoms' in processing.list_global_properties()


class TestAttach:

    def test_attached_graphs_carry_the_prediction_and_leave_the_originals_alone(self):
        processing, graphs = molecule_graphs(noise=0.3)
        baseline = GlobalBaseline(['heavy_atoms', 'count_O'], Ridge(alpha=0.1), processing)
        baseline.fit(graphs)
        attached = baseline.attach(graphs)
        assert len(attached) == len(graphs)
        assert all('graph_baseline' not in g for g in graphs)
        assert np.allclose(np.stack([g['graph_baseline'] for g in attached]), baseline.predict(graphs))
        assert attached[0]['node_attributes'] is graphs[0]['node_attributes']      # shallow copies

    def test_graphs_that_have_a_value_are_kept_and_the_baseline_is_not_asked_again(self):
        processing, graphs = molecule_graphs(count=20)
        baseline = GlobalBaseline(['heavy_atoms'], Ridge(), processing)
        baseline.fit(graphs)
        graphs[2] = {**graphs[2], 'graph_baseline': np.array([42.0])}
        calls = []
        original = baseline.predict
        baseline.predict = lambda gs: calls.append(len(gs)) or original(gs)
        attached = baseline.attach(graphs)
        assert calls == [19] and attached[2]['graph_baseline'][0] == 42.0
        calls.clear()
        baseline.attach(attached)
        assert calls == []

    def test_a_model_uses_the_attached_value_instead_of_computing_it(self):
        from graph_attention_student.torch.data import data_list_from_graphs
        processing, graphs = molecule_graphs(count=10)
        baseline = GlobalBaseline(['heavy_atoms'], Ridge(), processing)
        baseline.fit(graphs)
        attached = baseline.attach(graphs)
        baseline.predict = lambda gs: (_ for _ in ()).throw(AssertionError('the baseline was computed again'))
        data_list = data_list_from_graphs(attached, baseline=baseline)
        assert len(data_list) == 10 and hasattr(data_list[0], 'baseline')
