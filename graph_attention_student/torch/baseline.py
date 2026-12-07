"""
A global baseline: the part of a graph property that is predicted from named global properties of the graph.

Some graph properties are dominated by something simple that is true of the whole graph, such as its size or
its composition. A model that is trained on the raw property then spends most of its capacity on that part, and
its explanations show it instead of what is specific to the structure. A ``GlobalBaseline`` takes this part out:
it fits a small regressor from a few named global properties of the graph (see
``visual_graph_datasets.processing.properties``) to the target value. A model that is given the baseline is
trained on the *residual* ``y - b(x)`` only.

Example:

.. code-block:: python

    processing = MoleculeProcessing()
    baseline = GlobalBaseline(
        properties=['heavy_atoms', 'crippen_logp'],
        regressor=MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1.0),
        processing=processing,
    )
    report = baseline.fit(graphs_train, graphs_val)   # fitted on graphs_train only
    baseline.predict(graphs)                          # (B, 1) array
    baseline.save('baseline.zip')

**Design**

The baseline stores *names*, not code: the property names, the import path of the Processing class that
computes them, and the fitted regressor. Everything can be restored from these three without any function
having to be pickled. The files are a small zip with ``baseline.json`` (human-readable) and
``regressor.joblib``; the same two files are embedded in model checkpoints, see ``write_to`` and ``load``.

The baseline overfits easily if the regressor is flexible: it then explains its own training graphs better
than new ones, the residuals of the training graphs become smaller than those the model will see later, and
the model is trained on an easier target than it is tested on. The baseline does not correct for this. It
compares the residual spread on the training and validation graphs when it is fitted and warns if they differ
clearly (``std_ratio_warn``); the remedy is a more regularised regressor.
"""
import difflib
import importlib
import importlib.machinery
import io
import json
import os
import sys
import typing as t
import warnings
import zipfile

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import visual_graph_datasets.typing as tv
from visual_graph_datasets.util import get_version as get_vgd_version


FORMAT_VERSION = 1
SPEC_FILE = 'baseline.json'
REGRESSOR_FILE = 'regressor.joblib'


class BaselineError(Exception):
    """
    Raised when a baseline cannot be constructed, fitted, saved or loaded.
    """
    pass


class BaselineWarning(UserWarning):
    """
    Warns about a baseline that is probably a poor choice, for example one that overfits.
    """
    pass


# == helpers ==

def import_object(path: str) -> t.Any:
    """
    Imports an object from the string ``path``, which has the form ``'package.module:Name'`` or
    ``'package.module.Name'``.
    """
    if ':' in path:
        module_name, _, name = path.partition(':')
    else:
        module_name, _, name = path.rpartition('.')
    if not module_name or not name:
        raise BaselineError(f'"{path}" is not an import path of the form "package.module:Name"')

    try:
        obj = importlib.import_module(module_name)
        for part in name.split('.'):
            obj = getattr(obj, part)
    except (ImportError, AttributeError) as exc:
        raise BaselineError(f'cannot import "{path}": {exc}') from exc
    return obj


def class_path(klass: type) -> str:
    """
    The import path ``'package.module:QualName'`` of a class.
    """
    return f'{klass.__module__}:{klass.__qualname__}'


def is_importable(klass: type) -> bool:
    """
    Whether ``klass`` can be found again by its import path in a fresh interpreter: it is defined at the
    top level of a module that lies on the import path, and not in a script, a function or a module that was
    loaded from a file by path (like the ``process.py`` that ships with a dataset).
    """
    module_name = klass.__module__
    if module_name == '__main__' or '<locals>' in klass.__qualname__:
        return False
    top_level = module_name.split('.')[0]
    if top_level not in sys.builtin_module_names and importlib.machinery.PathFinder.find_spec(top_level) is None:
        return False
    module = sys.modules.get(module_name)
    if module is None:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            return False
    obj = module
    for part in klass.__qualname__.split('.'):
        obj = getattr(obj, part, None)
    return obj is klass


def _number(value: t.Any) -> t.Optional[float]:
    """
    A JSON-safe float: ``None`` for NaN and infinity.
    """
    value = float(value)
    return value if np.isfinite(value) else None


def _versions() -> dict:
    """
    The versions of the libraries that the stored regressor and property values depend on.
    """
    return {'sklearn': sklearn.__version__, 'visual_graph_datasets': get_vgd_version()}


class GlobalBaseline:
    """
    Predicts a graph property from named global properties of the graph.

    :param properties: The names of the global properties that are the input of the regressor. They have to
        be in ``processing.list_global_properties()``.
    :param regressor: An *instance* of a scikit-learn style regressor (``fit`` and ``predict``). It is cloned,
        so the given object is not modified.
    :param processing: The Processing instance that computes the properties, usually the one that ships with
        the dataset (``reader.read_process().processing``).
    :param scale: Whether to standardise the properties and the target around the regressor. This is what
        most regressors, in particular neural ones, need.
    :param std_ratio_warn: ``fit`` warns if the standard deviation of the residuals of the validation graphs
        is more than this factor larger than that of the training graphs.
    """

    def __init__(self,
                 properties: t.Sequence[str],
                 regressor: t.Any,
                 processing: t.Any,
                 scale: bool = True,
                 std_ratio_warn: float = 1.3,
                 ):
        self._configure(properties, regressor, processing, scale, std_ratio_warn)
        # The fitted model (the regressor, wrapped with scalers if scale=True). None until fit() was called.
        self.model: t.Optional[t.Any] = None
        # The dict that fit() returns: quality of the baseline on the training and validation graphs.
        self.fit_report: t.Optional[dict] = None

    def _configure(self, properties, regressor, processing, scale, std_ratio_warn) -> None:
        properties = list(properties)
        if not properties:
            raise BaselineError('a baseline needs at least one property name')
        if len(set(properties)) != len(properties):
            raise BaselineError(f'the property names have to be unique, got {properties}')
        if isinstance(regressor, type) or not (hasattr(regressor, 'fit') and hasattr(regressor, 'predict')):
            raise BaselineError(
                f'regressor has to be an instance of a scikit-learn style regressor, got {regressor!r}. '
                f'Pass for example Ridge(alpha=1.0), not Ridge.'
            )
        if not hasattr(processing, 'list_global_properties'):
            raise BaselineError(
                f'{processing!r} has no global properties. It has to be a Processing instance from '
                f'visual_graph_datasets >= 0.18.'
            )

        catalogue = processing.list_global_properties()
        for name in properties:
            if name not in catalogue:
                close = difflib.get_close_matches(name, list(catalogue), n=3)
                hint = f' Did you mean {", ".join(repr(c) for c in close)}?' if close else ''
                raise BaselineError(
                    f'unknown global property "{name}" for {type(processing).__name__}.{hint} '
                    f'See processing.list_global_properties().'
                )

        self.properties = properties
        self.regressor = regressor
        self.processing = processing
        self.scale = bool(scale)
        self.std_ratio_warn = float(std_ratio_warn)
        # Fails now, before any training, if the properties could not be computed after loading.
        self.processing_class = self._resolve_processing_class()

    def _resolve_processing_class(self) -> type:
        """
        Finds the class by which the properties can be computed again after loading: the most specific
        importable class in the MRO of the processing that implements every property in the same way.
        """
        registry = self.processing.global_property_registry()
        problems = []
        for klass in type(self.processing).__mro__:
            if not hasattr(klass, 'global_property_registry') or not hasattr(klass, 'graph_attribute_info'):
                continue
            if not is_importable(klass):
                continue
            klass_registry = klass.global_property_registry()
            mismatched = [name for name in self.properties
                          if name in registry and (name not in klass_registry
                                                   or klass_registry[name][1] is not registry[name][1])]
            if mismatched:
                problems.append((klass, mismatched))
                continue
            baked_only = [name for name in self.properties if name not in registry]
            if baked_only:
                try:
                    if not set(baked_only) <= set(klass().graph_attribute_names()):
                        continue
                except Exception:
                    continue
            return klass

        message = ', '.join(f'"{n}"' for n in self.properties if n in registry)
        owners = sorted({getattr(registry[n][1], '__qualname__', '?').split('.')[0] for n in self.properties if n in registry})
        raise BaselineError(
            f'the properties {message} of {type(self.processing).__name__} cannot be restored from a saved '
            f'baseline: they are defined in {", ".join(owners)}, which cannot be imported by name (it is '
            f'defined in a script, a function or a dataset\'s process.py). Move the Processing subclass into '
            f'an importable module.'
        )

    # == fitting ==

    def _build_model(self) -> t.Any:
        regressor = clone(self.regressor)
        if not self.scale:
            return regressor
        return TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), regressor),
            transformer=StandardScaler(),
        )

    @staticmethod
    def _targets(graphs: t.Sequence[tv.GraphDict]) -> np.ndarray:
        targets = np.array([np.asarray(graph['graph_labels'], dtype=float).reshape(-1) for graph in graphs])
        if targets.ndim != 2 or targets.shape[1] != 1:
            raise BaselineError(
                f'a baseline predicts a single target, but graph_labels has shape {targets.shape[1:]} per graph'
            )
        return targets

    def property_matrix(self, graphs: t.Sequence[tv.GraphDict]) -> np.ndarray:
        """
        The values of the baseline's properties for ``graphs``, an array of shape (number of graphs, number of
        properties).

        :raises BaselineError: If a property is not finite for one of the graphs.
        """
        values = self.processing.global_properties_many(graphs, self.properties)
        bad = np.argwhere(~np.isfinite(values))
        if len(bad):
            index, column = bad[0]
            raise BaselineError(f'property "{self.properties[column]}" is not finite for graph {index}')
        return values

    def _statistics(self, graphs: t.Sequence[tv.GraphDict]) -> t.Tuple[dict, np.ndarray]:
        targets = self._targets(graphs)[:, 0]
        predictions = self.model.predict(self.property_matrix(graphs)).reshape(-1)
        residuals = targets - predictions
        statistics = {
            'n': len(graphs),
            'r2': _number(r2_score(targets, predictions)) if len(graphs) > 1 else None,
            'mae': _number(mean_absolute_error(targets, predictions)),
            'residual_std': _number(residuals.std()),
            'target_std': _number(targets.std()),
        }
        return statistics, residuals

    def fit(self,
            graphs_train: t.Sequence[tv.GraphDict],
            graphs_val: t.Optional[t.Sequence[tv.GraphDict]] = None,
            ) -> dict:
        """
        Fits the regressor on the training graphs. The validation graphs are never used for fitting, only to
        judge whether the baseline overfits.

        :param graphs_train: The graphs to fit on. Each needs ``graph_labels`` with a single value.
        :param graphs_val: Optionally, graphs to compare the residuals against.

        :returns: The fit report, also available as ``fit_report``: statistics (``n``, ``r2``, ``mae``,
            ``residual_std``, ``target_std``) under ``train`` and, if validation graphs were given, ``val``,
            plus ``std_ratio`` (validation over training residual std) and ``warnings``.
        """
        targets = self._targets(graphs_train)
        if len(graphs_train) < 2 or float(targets.std()) == 0.0:
            raise BaselineError('the training targets are constant or there are fewer than two graphs')

        features = self.property_matrix(graphs_train)
        model = self._build_model()
        model.fit(features, targets[:, 0])
        self.model = model

        report: dict = {'properties': list(self.properties), 'warnings': []}
        report['train'], residuals_train = self._statistics(graphs_train)
        if graphs_val is not None and len(graphs_val) > 0:
            report['val'], residuals_val = self._statistics(graphs_val)
            std_train = max(float(residuals_train.std()), 1e-12)
            report['std_ratio'] = _number(float(residuals_val.std()) / std_train)
            if report['std_ratio'] is None or report['std_ratio'] > self.std_ratio_warn:
                message = (
                    f'the baseline probably overfits: the residuals of the validation graphs have a standard '
                    f'deviation of {report["val"]["residual_std"]:.4g}, that of the training graphs '
                    f'{report["train"]["residual_std"]:.4g} (ratio {report["std_ratio"]}, limit '
                    f'{self.std_ratio_warn}). The model would be trained on an easier target than it is '
                    f'tested on. Use a more regularised regressor.'
                )
                report['warnings'].append(message)
                warnings.warn(message, BaselineWarning, stacklevel=2)

        self.fit_report = report
        return report

    @property
    def is_fitted(self) -> bool:
        return self.model is not None

    def predict(self, graphs: t.Sequence[tv.GraphDict]) -> np.ndarray:
        """
        The baseline value ``b(x)`` for every graph.

        :returns: An array of shape (number of graphs, 1).
        """
        if not self.is_fitted:
            raise BaselineError('the baseline has to be fitted first, call fit()')
        if len(graphs) == 0:
            return np.zeros((0, 1))
        return self.model.predict(self.property_matrix(graphs)).reshape(-1, 1)

    def attach(self, graphs: t.Sequence[tv.GraphDict]) -> t.List[tv.GraphDict]:
        """
        Returns shallow copies of ``graphs`` that carry their baseline value as ``graph['graph_baseline']``.

        The model uses such a value instead of computing it again. This saves the repeated cost of computing the
        properties for graphs that are predicted many times, for example the validation graphs that the training
        callbacks evaluate after every epoch. Graphs that already have a value are returned as they are.
        """
        graphs = list(graphs)
        missing = [i for i, graph in enumerate(graphs) if 'graph_baseline' not in graph]
        if missing:
            values = self.predict([graphs[i] for i in missing])
            for i, value in zip(missing, values):
                graphs[i] = {**graphs[i], 'graph_baseline': value}
        return graphs

    # == saving and loading ==

    def to_spec(self) -> dict:
        """
        The human-readable description of the baseline that is stored as ``baseline.json``.
        """
        return {
            'format_version': FORMAT_VERSION,
            'properties': list(self.properties),
            'processing': class_path(self.processing_class),
            'regressor_file': REGRESSOR_FILE,
            'regressor': type(self.regressor).__name__,
            'scale': self.scale,
            'std_ratio_warn': self.std_ratio_warn,
            'versions': _versions(),
            'fit_report': self.fit_report,
        }

    def write_to(self, archive: zipfile.ZipFile, prefix: str = '') -> None:
        """
        Writes the two baseline files into an open zip archive, below the folder ``prefix`` (for example
        ``'model/baseline/'`` inside a checkpoint).
        """
        if not self.is_fitted:
            raise BaselineError('the baseline has to be fitted before it can be saved, call fit()')
        buffer = io.BytesIO()
        joblib.dump(self.model, buffer)
        archive.writestr(prefix + SPEC_FILE, json.dumps(self.to_spec(), indent=2, allow_nan=False))
        archive.writestr(prefix + REGRESSOR_FILE, buffer.getvalue())

    def save(self, path: str) -> None:
        """
        Saves the baseline as a small standalone zip file with ``baseline.json`` and ``regressor.joblib``.
        """
        with zipfile.ZipFile(path, mode='w', compression=zipfile.ZIP_DEFLATED) as archive:
            self.write_to(archive)

    @staticmethod
    def find_prefix(names: t.Sequence[str], required: bool = True) -> t.Optional[str]:
        """
        The folder inside an archive, given its member ``names``, that holds the baseline files: the root of a
        standalone file or ``<top folder>/baseline/`` in a checkpoint.

        :param required: If True, an archive without a baseline is an error, otherwise ``None`` is returned.

        :raises BaselineError: If the archive holds more than one baseline, or none and ``required`` is True.
        """
        if SPEC_FILE in names:
            return ''
        found = [name[:-len(SPEC_FILE)] for name in names if name.endswith('/baseline/' + SPEC_FILE)]
        if not found:
            if not required:
                return None
            raise BaselineError('the file contains no baseline: there is no baseline.json in it')
        if len(found) > 1:
            raise BaselineError(f'the file contains more than one baseline: {found}')
        return found[0]

    @classmethod
    def read_from(cls,
                  archive: zipfile.ZipFile,
                  prefix: str = '',
                  processing: t.Optional[t.Any] = None,
                  ) -> 'GlobalBaseline':
        """
        Reads a baseline from the folder ``prefix`` of an open zip archive. See :meth:`load`.
        """
        try:
            spec = json.loads(archive.read(prefix + SPEC_FILE))
            model = joblib.load(io.BytesIO(archive.read(prefix + spec.get('regressor_file', REGRESSOR_FILE))))
        except KeyError as exc:
            raise BaselineError(f'the baseline files are missing from the archive: {exc}') from exc
        if spec.get('format_version') != FORMAT_VERSION:
            raise BaselineError(f'unsupported baseline format version {spec.get("format_version")}')

        saved, current = spec.get('versions', {}), _versions()
        for library in current:
            if saved.get(library) != current[library]:
                warnings.warn(
                    f'the baseline was saved with {library} {saved.get(library)}, this is {current[library]}. '
                    f'Predictions may differ or loading may fail.', BaselineWarning, stacklevel=2)

        if processing is None:
            klass = import_object(spec['processing'])
            try:
                processing = klass()
            except Exception as exc:
                raise BaselineError(
                    f'cannot create {spec["processing"]} without arguments: {exc}. Pass the instance with '
                    f'processing=.') from exc

        inner = model.regressor_[-1] if spec['scale'] else model
        baseline = cls.__new__(cls)
        baseline._configure(spec['properties'], clone(inner), processing, spec['scale'], spec['std_ratio_warn'])
        baseline.model = model
        baseline.fit_report = spec.get('fit_report')
        return baseline

    @classmethod
    def load(cls, path: str, processing: t.Optional[t.Any] = None) -> 'GlobalBaseline':
        """
        Loads a baseline from a standalone file written by :meth:`save` or from a model checkpoint that
        contains one.

        :param path: The file.
        :param processing: The Processing instance to compute the properties with. By default the class
            that was stored with the baseline is imported and created without arguments.
        """
        with zipfile.ZipFile(path) as archive:
            prefix = cls.find_prefix(archive.namelist())
            return cls.read_from(archive, prefix, processing)

    # == construction from an experiment parameter ==

    @classmethod
    def from_spec(cls, spec: dict, processing: t.Any) -> 'GlobalBaseline':
        """
        Creates an unfitted baseline from the ``BASELINE`` parameter of an experiment, a dict with the keys
        ``properties``, ``regressor`` (an import path such as ``'sklearn.linear_model.Ridge'``, or an
        instance), optionally ``regressor_kwargs``, ``scale`` and ``std_ratio_warn``.
        """
        unknown = set(spec) - {'properties', 'regressor', 'regressor_kwargs', 'scale', 'std_ratio_warn'}
        if unknown:
            raise BaselineError(f'unknown keys in the baseline specification: {sorted(unknown)}')
        for key in ('properties', 'regressor'):
            if key not in spec:
                raise BaselineError(f'the baseline specification needs the key "{key}"')

        regressor = spec['regressor']
        if isinstance(regressor, str):
            regressor = import_object(regressor)(**spec.get('regressor_kwargs', {}))
        elif spec.get('regressor_kwargs'):
            raise BaselineError('regressor_kwargs can only be used with a regressor given as an import path')

        return cls(
            properties=spec['properties'],
            regressor=regressor,
            processing=processing,
            scale=spec.get('scale', True),
            std_ratio_warn=spec.get('std_ratio_warn', 1.3),
        )

    def __getstate__(self) -> dict:
        # The Processing instance holds click commands, which cannot be pickled, and a dataloader with worker
        # processes pickles its dataset. A pickled baseline therefore carries its archive (the same bytes that
        # are saved to disk) and recreates the Processing from its class path, without arguments.
        if self.is_fitted:
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, mode='w') as archive:
                self.write_to(archive)
            return {'archive': buffer.getvalue()}
        return {'unfitted': {
            'properties': self.properties, 'regressor': self.regressor, 'scale': self.scale,
            'std_ratio_warn': self.std_ratio_warn, 'processing': class_path(self.processing_class),
        }}

    def __setstate__(self, state: dict) -> None:
        if 'archive' in state:
            with zipfile.ZipFile(io.BytesIO(state['archive'])) as archive:
                restored = GlobalBaseline.read_from(archive, '')
            self.__dict__.update(restored.__dict__)
        else:
            spec = state['unfitted']
            self._configure(spec['properties'], spec['regressor'], import_object(spec['processing'])(),
                            spec['scale'], spec['std_ratio_warn'])
            self.model = None
            self.fit_report = None

    def __repr__(self) -> str:
        state = 'fitted' if self.is_fitted else 'not fitted'
        return (f'GlobalBaseline({self.properties}, {type(self.regressor).__name__}, '
                f'{type(self.processing).__name__}, {state})')


# == baselines inside model checkpoints ==
#
# A checkpoint written by ``torch.save`` is a zip archive whose members all live in one top folder that is named
# after the file (``model/data.pkl`` for ``model.ckpt``). ``torch.load`` ignores further members inside that
# folder but refuses members outside of it, so the baseline files go to ``<top folder>/baseline/``.

def append_to_checkpoint(path: str, baseline: GlobalBaseline) -> None:
    """
    Adds the baseline files to an existing checkpoint file written by ``torch.save``.
    """
    with zipfile.ZipFile(path, mode='a') as archive:
        names = archive.namelist()
        if not names:
            raise BaselineError(f'"{path}" is an empty archive, it is not a torch checkpoint')
        top_folder = names[0].split('/')[0]
        if not all(name.startswith(top_folder + '/') for name in names):
            raise BaselineError(f'the members of "{path}" do not share one top folder, it is not a torch checkpoint')
        baseline.write_to(archive, prefix=f'{top_folder}/baseline/')


def read_from_checkpoint(path: str, processing: t.Optional[t.Any] = None) -> t.Optional[GlobalBaseline]:
    """
    Reads the baseline from a checkpoint file, or returns ``None`` if the checkpoint has none.
    """
    if not zipfile.is_zipfile(path):
        return None
    with zipfile.ZipFile(path) as archive:
        prefix = GlobalBaseline.find_prefix(archive.namelist(), required=False)
        if prefix is None:
            return None
        return GlobalBaseline.read_from(archive, prefix, processing)


# == use in the experiments ==

def load_dataset_processing(dataset_path: str) -> t.Any:
    """
    Loads the Processing instance that ships with a visual graph dataset as ``process.py``.
    """
    from visual_graph_datasets.util import dynamic_import
    path = os.path.join(dataset_path, 'process.py')
    if not os.path.exists(path):
        raise BaselineError(f'the dataset "{dataset_path}" has no process.py, so there is no Processing to compute '
                            f'the global properties with')
    return dynamic_import(path, 'process_baseline').processing


def fit_baseline_from_spec(spec: dict,
                           processing: t.Any,
                           graphs_train: t.Sequence[tv.GraphDict],
                           graphs_val: t.Sequence[tv.GraphDict],
                           log: t.Callable[[str], None] = print,
                           ) -> GlobalBaseline:
    """
    Creates the baseline described by the ``BASELINE`` parameter of an experiment, fits it on the training graphs
    and logs how it did. This is the one place where both training pipelines do that.

    :param spec: The ``BASELINE`` dict, see :meth:`GlobalBaseline.from_spec`.
    :param processing: The Processing instance that computes the properties.
    :param graphs_train: The graphs to fit on.
    :param graphs_val: The graphs to compare the residuals against.
    :param log: The function that receives the log lines.
    """
    baseline = GlobalBaseline.from_spec(spec, processing)
    log(f'fitting the global baseline on {len(graphs_train)} training graphs: '
        f'{", ".join(baseline.properties)} ({type(baseline.regressor).__name__})')
    report = baseline.fit(graphs_train, graphs_val)
    for name in ('train', 'val'):
        if name in report:
            stats = report[name]
            log(f' * {name}: R2 {stats["r2"]:.3f}, MAE {stats["mae"]:.4g}, residual std {stats["residual_std"]:.4g} '
                f'(target std {stats["target_std"]:.4g})')
    for warning in report['warnings']:
        log(f' ! {warning}')
    return baseline
