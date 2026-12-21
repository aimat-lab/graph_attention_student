"""
Unittests for ``Megan`` with a global baseline: the model is trained on the residual, predictions are totals,
and the baseline travels inside the checkpoint.
"""
import os
import shutil
import zipfile

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from sklearn.linear_model import Ridge
from torch_geometric.loader import DataLoader
from visual_graph_datasets.processing.generic import GenericProcessing

from graph_attention_student.testing import get_mock_graphs
from graph_attention_student.torch.baseline import BaselineError
from graph_attention_student.torch.baseline import GlobalBaseline
from graph_attention_student.torch.data import data_list_from_graphs
from graph_attention_student.torch.megan import Megan, MeganEnsemble

NODE_DIM, EDGE_DIM = 4, 2


def size_dependent_graphs(num: int = 80, noise: float = 0.2):
    """
    Mock graphs whose label grows with the number of nodes, so that a baseline on ``num_nodes`` explains most of it.
    """
    graphs = get_mock_graphs(num=num, num_node_attributes=NODE_DIM, num_edge_attributes=EDGE_DIM, num_outputs=1)
    rng = np.random.default_rng(0)
    for graph in graphs:
        graph['graph_labels'] = np.array([0.3 * len(graph['node_indices']) + noise * rng.normal()])
    return graphs


def fitted_baseline(graphs):
    baseline = GlobalBaseline(['num_nodes', 'num_edges'], Ridge(alpha=1e-6), GenericProcessing())
    baseline.fit(graphs)
    return baseline


def build_model(baseline=None, **kwargs):
    arguments = dict(node_dim=NODE_DIM, edge_dim=EDGE_DIM, units=[16, 16, 16], num_channels=2, final_units=[16, 1],
                     importance_factor=1.0, importance_mode='regression', prediction_mode='regression')
    arguments.update(kwargs)
    return Megan(baseline=baseline, **arguments)


class TestTargets:

    def test_the_target_is_the_label_minus_the_baseline(self):
        graphs = size_dependent_graphs()
        baseline = fitted_baseline(graphs)
        model = build_model(baseline)
        batch = next(iter(DataLoader(data_list_from_graphs(graphs, baseline=baseline), batch_size=16)))
        targets = model._targets(batch)
        assert targets.shape == (16, 1)
        assert torch.allclose(targets, batch.y.view(-1, 1) - batch.baseline, atol=1e-6)

    def test_a_perfect_baseline_leaves_nothing_to_learn(self):
        graphs = size_dependent_graphs(noise=0.0)
        baseline = fitted_baseline(graphs)
        batch = next(iter(DataLoader(data_list_from_graphs(graphs, baseline=baseline), batch_size=32)))
        assert build_model(baseline)._targets(batch).abs().max() < 1e-3

    def test_without_a_baseline_the_target_is_the_label(self):
        graphs = size_dependent_graphs()
        batch = next(iter(DataLoader(data_list_from_graphs(graphs), batch_size=16)))
        assert torch.equal(build_model()._targets(batch), batch.y.view(-1, 1))

    def test_training_on_data_without_the_baseline_fails_clearly(self):
        graphs = size_dependent_graphs()
        model = build_model(fitted_baseline(graphs))
        batch = next(iter(DataLoader(data_list_from_graphs(graphs), batch_size=16)))
        with pytest.raises(BaselineError, match='data_list_from_graphs'):
            model.training_step(batch, 0)

    def test_the_regression_reference_follows_the_residual(self):
        graphs = size_dependent_graphs()
        baseline = fitted_baseline(graphs)
        model = build_model(baseline)
        residuals = []
        for batch in DataLoader(data_list_from_graphs(graphs, baseline=baseline), batch_size=32):
            model.training_step(batch, 0)
            residuals.append((batch.y.view(-1, 1) - batch.baseline).numpy().reshape(-1))
            assert np.isclose(model.regression_reference.item(), np.concatenate(residuals).mean(), atol=1e-5)

    def test_training_runs_including_the_explanation_losses(self):
        graphs = size_dependent_graphs()
        baseline = fitted_baseline(graphs)
        model = build_model(baseline, explanation_objective='difference_margin', rdt_factor=1.0,
                            fidelity_subset_factor=1.0)
        loader = DataLoader(data_list_from_graphs(graphs, baseline=baseline), batch_size=32)
        pl.Trainer(max_epochs=2, accelerator='cpu', logger=False, enable_checkpointing=False,
                   enable_progress_bar=False).fit(model, train_dataloaders=loader)
        results = model.forward_graphs(graphs[:5])
        assert all(np.all(np.isfinite(r['graph_output'])) for r in results)


class TestConstruction:

    def test_an_unfitted_baseline_is_rejected(self):
        baseline = GlobalBaseline(['num_nodes'], Ridge(), GenericProcessing())
        with pytest.raises(BaselineError, match='fitted'):
            build_model(baseline)

    def test_only_regression_with_one_output_is_supported(self):
        baseline = fitted_baseline(size_dependent_graphs())
        with pytest.raises(BaselineError, match='regression'):
            build_model(baseline, prediction_mode='classification', importance_mode='classification',
                        final_units=[16, 2], num_channels=2)
        with pytest.raises(BaselineError, match='single target'):
            build_model(baseline, final_units=[16, 2])

    def test_something_that_is_not_a_baseline_is_rejected(self):
        with pytest.raises(BaselineError, match='GlobalBaseline'):
            build_model(baseline=Ridge())

    def test_the_embedded_marker_without_files_explains_itself(self):
        with pytest.raises(BaselineError, match='Megan.load'):
            build_model(baseline='embedded')

    def test_an_ensemble_with_a_baseline_is_rejected(self):
        baseline = fitted_baseline(size_dependent_graphs())
        with pytest.raises(NotImplementedError, match='baseline'):
            MeganEnsemble([build_model(baseline), build_model(baseline)])


class TestPrediction:

    def test_totals_residuals_and_baselines(self):
        graphs = size_dependent_graphs(num=20)
        baseline = fitted_baseline(graphs)
        model = build_model(baseline).eval()
        results = model.forward_graphs(graphs)
        assert len(results) == len(graphs)
        for result, graph, expected in zip(results, graphs, baseline.predict(graphs)):
            assert 'graph_total' not in result
            assert np.allclose(result['graph_baseline'], expected, atol=1e-5)
            assert np.allclose(result['graph_output'], result['graph_baseline'] + result['graph_residual'], atol=1e-5)

    def test_predict_graphs_returns_the_total_unless_asked_for_the_residual(self):
        graphs = size_dependent_graphs(num=20)
        baseline = fitted_baseline(graphs)
        model = build_model(baseline).eval()
        results = model.forward_graphs(graphs)
        totals = np.stack([r['graph_output'] for r in results])
        residuals = np.stack([r['graph_residual'] for r in results])
        assert np.allclose(model.predict_graphs(graphs), totals)
        assert np.allclose(model.predict_graphs(graphs, residual=True), residuals)
        assert np.allclose(model.predict_graph(graphs[0]), totals[0])

    def test_a_model_without_baseline_is_unchanged(self):
        graphs = size_dependent_graphs(num=10)
        model = build_model().eval()
        result = model.forward_graphs(graphs)[0]
        assert not {'graph_baseline', 'graph_residual', 'graph_total'} & set(result)
        assert np.array_equal(model.predict_graphs(graphs), model.predict_graphs(graphs, residual=True))
        assert model.hparams['baseline'] is None

    def test_a_trained_model_predicts_the_property_not_the_residual(self):
        graphs = size_dependent_graphs(num=120, noise=0.05)
        baseline = fitted_baseline(graphs)
        model = build_model(baseline, learning_rate=1e-2)
        loader = DataLoader(data_list_from_graphs(graphs, baseline=baseline), batch_size=32, shuffle=True)
        pl.Trainer(max_epochs=20, accelerator='cpu', logger=False, enable_checkpointing=False,
                   enable_progress_bar=False).fit(model, train_dataloaders=loader)
        model.eval()
        labels = np.array([g['graph_labels'] for g in graphs])
        error = np.abs(model.predict_graphs(graphs) - labels).mean()
        assert error < 0.5  # the labels span about 3 units; a residual-only prediction would be off by their mean
        assert np.abs(model.predict_graphs(graphs, residual=True)).mean() < 0.5

    def test_the_approximation_labels_refer_to_the_residual(self):
        graphs = size_dependent_graphs(num=30)
        baseline = fitted_baseline(graphs)
        model = build_model(baseline).eval()
        results = model.forward_graphs(graphs)
        labels = np.array([g['graph_labels'] for g in graphs])

        out_true, _ = model._predict_approximate(results, labels)
        residual = labels - baseline.predict(graphs)
        expected = np.concatenate([residual <= residual.mean(), residual > residual.mean()], axis=1)
        assert np.array_equal(out_true, expected)

    def test_leave_one_out_deviations_work(self):
        graphs = size_dependent_graphs(num=12)
        model = build_model(fitted_baseline(graphs)).eval()
        deviations = model.leave_one_out_deviations(graphs)
        assert deviations.shape == (12, 1, 2) and np.all(np.isfinite(deviations))


class TestCheckpoint:

    def saved(self, tmp_path, name='model.ckpt'):
        graphs = size_dependent_graphs(num=20)
        baseline = fitted_baseline(graphs)
        model = build_model(baseline).eval()
        path = str(tmp_path / name)
        model.save(path)
        return model, graphs, path

    def test_the_baseline_files_are_inside_the_checkpoint(self, tmp_path):
        _, _, path = self.saved(tmp_path)
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
        assert 'model/baseline/baseline.json' in names and 'model/baseline/regressor.joblib' in names
        assert all(name.startswith('model/') for name in names)

    def test_loading_restores_the_baseline_and_the_predictions(self, tmp_path):
        model, graphs, path = self.saved(tmp_path)
        loaded = Megan.load(path)
        assert isinstance(loaded.baseline, GlobalBaseline) and loaded.baseline.is_fitted
        assert loaded.baseline.properties == ['num_nodes', 'num_edges']
        assert np.allclose(loaded.predict_graphs(graphs), model.predict_graphs(graphs), atol=1e-6)
        assert np.allclose(loaded.predict_graphs(graphs, residual=True), model.predict_graphs(graphs, residual=True), atol=1e-6)

    def test_the_checkpoint_still_loads_with_weights_only(self, tmp_path):
        _, _, path = self.saved(tmp_path)
        checkpoint = torch.load(path, weights_only=True, map_location='cpu')
        assert checkpoint['hyper_parameters']['baseline'] == 'embedded'

    def test_a_copied_and_renamed_checkpoint_keeps_its_baseline(self, tmp_path):
        model, graphs, path = self.saved(tmp_path)
        copy = str(tmp_path / 'renamed.ckpt')
        shutil.copy(path, copy)
        assert np.allclose(Megan.load(copy).predict_graphs(graphs), model.predict_graphs(graphs), atol=1e-6)

    def test_a_loaded_model_can_be_saved_again(self, tmp_path):
        model, graphs, path = self.saved(tmp_path)
        again = str(tmp_path / 'again.ckpt')
        Megan.load(path).save(again)
        with zipfile.ZipFile(again) as archive:
            assert 'again/baseline/baseline.json' in archive.namelist()
        assert np.allclose(Megan.load(again).predict_graphs(graphs), model.predict_graphs(graphs), atol=1e-6)

    def test_a_model_without_baseline_has_no_baseline_files(self, tmp_path):
        path = str(tmp_path / 'plain.ckpt')
        build_model().save(path)
        with zipfile.ZipFile(path) as archive:
            assert not [n for n in archive.namelist() if 'baseline' in n]
        assert Megan.load(path).baseline is None

    def test_a_checkpoint_from_before_the_baseline_existed_loads(self, tmp_path):
        path = str(tmp_path / 'old.ckpt')
        model = build_model()
        hyper_parameters = {k: v for k, v in dict(model.hparams).items() if k != 'baseline'}
        torch.save({'state_dict': model.state_dict(), 'hyper_parameters': hyper_parameters,
                    'pytorch-lightning_version': pl.__version__, 'version': '1.6.0'}, path)
        assert Megan.load(path).baseline is None

    def test_loading_without_the_files_explains_itself(self, tmp_path):
        _, _, path = self.saved(tmp_path)
        plain = str(tmp_path / 'stripped.ckpt')
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(plain, 'w') as target:
            for item in source.infolist():
                if 'baseline' not in item.filename:
                    target.writestr(item.filename.replace('model/', 'stripped/'), source.read(item.filename))
        with pytest.raises(Exception, match='baseline'):
            Megan.load(plain)


class TestDiagnosticReport:
    """
    The report shows total and residual metrics side by side and judges the prediction on the residual.
    """

    def test_report_has_a_baseline_block_and_both_views(self):
        from graph_attention_student.torch import evaluation as ev
        graphs = size_dependent_graphs(num=40)
        baseline = fitted_baseline(graphs)
        model = build_model(baseline).eval()
        report = ev.compute_diagnostics(model, graphs)

        block = report['baseline']
        assert block['properties'] == ['num_nodes', 'num_edges'] and block['regressor'] == 'Ridge'
        assert block['processing'] == 'GenericProcessing'
        assert block['on_eval_graphs']['r2'] > 0.9
        assert block['on_eval_graphs']['residual_share_of_variance'] == pytest.approx(1 - block['on_eval_graphs']['r2'])
        assert block['fit_report']['train']['n'] == 40

        prediction = report['axes']['prediction']
        assert prediction['judged_on'] == 'residual'
        assert {'r2', 'mae', 'rmse'} <= set(prediction['residual'])
        import json
        json.dumps(report, allow_nan=False)

    def test_a_high_total_r2_does_not_hide_an_untrained_residual(self):
        from graph_attention_student.torch import evaluation as ev
        graphs = size_dependent_graphs(num=60, noise=0.05)
        baseline = fitted_baseline(graphs)
        model = build_model(baseline).eval()       # the network itself is untrained
        report = ev.compute_diagnostics(model, graphs)
        prediction = report['axes']['prediction']
        assert report['baseline']['on_eval_graphs']['r2'] > 0.9    # the baseline alone explains the property
        assert prediction['residual']['r2'] < ev.PRED_R2_WARN      # the network has learned nothing of the rest
        assert prediction['verdict'] == ev.WARN

    def test_a_model_without_baseline_reports_as_before(self):
        from graph_attention_student.torch import evaluation as ev
        graphs = size_dependent_graphs(num=20)
        report = ev.compute_diagnostics(build_model().eval(), graphs)
        assert 'baseline' not in report
        assert 'residual' not in report['axes']['prediction'] and 'judged_on' not in report['axes']['prediction']

    def test_fidelity_magnitude_is_relative_to_the_residual_scale(self):
        from graph_attention_student.torch import evaluation as ev
        graphs = size_dependent_graphs(num=40)
        baseline = fitted_baseline(graphs)
        model = build_model(baseline).eval()
        report = ev.compute_diagnostics(model, graphs)
        residual = np.array([g['graph_labels'] for g in graphs]) - baseline.predict(graphs)
        assert report['axes']['fidelity_magnitude']['target_scale'] == pytest.approx(float(residual.std()), rel=1e-4)

    def test_fit_warnings_reach_the_report_and_the_files_are_written(self, tmp_path):
        import json
        from graph_attention_student.torch import evaluation as ev
        from graph_attention_student.torch.baseline import BaselineWarning
        graphs = size_dependent_graphs(num=60, noise=0.5)
        baseline = GlobalBaseline(['num_nodes'], Ridge(), GenericProcessing(), std_ratio_warn=0.01)
        with pytest.warns(BaselineWarning):
            baseline.fit(graphs[:40], graphs[40:])
        model = build_model(baseline).eval()

        report = ev.generate_diagnostic_report(model, graphs[40:], str(tmp_path))
        assert report['baseline']['warnings']
        with open(tmp_path / 'report.json') as file:
            assert json.load(file)['baseline']['warnings']
        assert (tmp_path / 'scorecard.png').exists()


class TestOnnxExport:
    """
    The ONNX graph is the trained network, which predicts only the residual: the baseline is added outside of it. An
    export would therefore return wrong values without any error, so it has to be refused. These tests do not need the
    ``export`` extra, the check comes before the dependencies.
    """

    def test_the_export_refuses_a_model_with_a_baseline(self, tmp_path):
        from graph_attention_student.torch.export.onnx_export import ExportError, export_megan_onnx
        graphs = size_dependent_graphs(20)
        model = build_model(fitted_baseline(graphs))
        with pytest.raises(ExportError, match='global baseline'):
            export_megan_onnx(model, str(tmp_path), graphs[:3])
        assert list(tmp_path.iterdir()) == []

    def test_the_method_refuses_it_too(self, tmp_path):
        from graph_attention_student.torch.export.onnx_export import ExportError
        graphs = size_dependent_graphs(20)
        model = build_model(fitted_baseline(graphs))
        with pytest.raises(ExportError, match='BASELINE = None'):
            model.export_onnx(str(tmp_path), graphs[:3])

    def test_a_model_without_a_baseline_is_not_refused_for_that_reason(self, tmp_path):
        from graph_attention_student.torch.export.onnx_export import ExportError, export_megan_onnx
        model = build_model()
        # No example graphs: refused either for the missing graphs or, without the export extra, for the missing
        # dependency. Never because of a baseline.
        with pytest.raises(ExportError) as info:
            export_megan_onnx(model, str(tmp_path), [])
        assert 'baseline' not in str(info.value)
